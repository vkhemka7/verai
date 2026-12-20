"""
Unified model interface for local mlx-lm and API models (Anthropic, OpenAI).

Usage:
    model = Model.from_name("claude-opus-4-8")  # API
    model = Model.from_name("mlx://mlx-community/Qwen2.5-Coder-7B-Instruct-4bit")
    result = model.fix(spec=..., buggy_code=...)
"""

from __future__ import annotations

import logging
import os
import re
import sys
import time
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prompt template (versioned)
# ---------------------------------------------------------------------------

PROMPT_VERSION = "v1"

# --- fix mode (original): spec + buggy code -> corrected module ---

SYSTEM_PROMPT = """\
You are an expert RTL designer. When given a Verilog module specification and \
a buggy implementation, output the corrected full module — nothing else. \
Return only the Verilog code inside a fenced code block like:
```verilog
<corrected module here>
```
Do not explain; output only the code block."""

USER_TEMPLATE = """\
## Specification
{spec}

## Buggy Implementation
```verilog
{buggy_code}
```

Output the corrected Verilog module."""

# --- spec_only mode: spec only -> write from scratch ---

SPEC_ONLY_SYSTEM_PROMPT = """\
You are an expert RTL designer. When given a Verilog module specification, \
write a complete, correct implementation — nothing else. \
Return only the Verilog code inside a fenced code block like:
```verilog
<module here>
```
Do not explain; output only the code block."""

SPEC_ONLY_USER_TEMPLATE = """\
## Specification
{spec}

Write a correct Verilog module that satisfies this specification."""

# --- code_only mode: buggy code only, no spec -> corrected module ---

CODE_ONLY_SYSTEM_PROMPT = """\
You are an expert RTL designer. When given a buggy Verilog module, \
output the corrected full module — nothing else. \
Return only the Verilog code inside a fenced code block like:
```verilog
<corrected module here>
```
Do not explain; output only the code block."""

CODE_ONLY_USER_TEMPLATE = """\
## Buggy Implementation
```verilog
{buggy_code}
```

Output the corrected Verilog module."""


def build_prompt(spec: str, buggy_code: str, mode: str = "fix") -> tuple[str, str]:
    """Return (system_prompt, user_message) for the given mode."""
    if mode == "spec_only":
        return SPEC_ONLY_SYSTEM_PROMPT, SPEC_ONLY_USER_TEMPLATE.format(spec=spec)
    elif mode == "code_only":
        return CODE_ONLY_SYSTEM_PROMPT, CODE_ONLY_USER_TEMPLATE.format(buggy_code=buggy_code)
    else:
        return SYSTEM_PROMPT, USER_TEMPLATE.format(spec=spec, buggy_code=buggy_code)


def extract_verilog(response: str) -> str | None:
    """Extract the first ```verilog ... ``` block from a model response."""
    # Try fenced block first
    m = re.search(r"```(?:verilog|sv)?\s*\n(.*?)```", response, re.DOTALL)
    if m:
        return m.group(1).strip()
    # Fallback: look for 'module ... endmodule'
    m = re.search(r"(module\s+\w+.*?endmodule)", response, re.DOTALL)
    if m:
        return m.group(1).strip()
    return None


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------

@dataclass
class ModelResult:
    model_name: str
    prompt_version: str
    raw_response: str
    extracted_code: Optional[str]
    truncated: bool
    latency_s: float
    error: Optional[str] = None
    # Multi-turn conversation history (user/assistant turns only, no system)
    conversation: Optional[list] = field(default=None, repr=False)
    system_prompt: Optional[str] = field(default=None, repr=False)


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------

class Model:
    name: str

    def fix(
        self,
        spec: str,
        buggy_code: str,
        max_new_tokens: int = 1024,
        temperature: float = 0.0,
        mode: str = "fix",
    ) -> ModelResult:
        raise NotImplementedError

    def continue_conversation(
        self,
        prev: "ModelResult",
        feedback_msg: str,
        max_new_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> "ModelResult":
        raise NotImplementedError

    @staticmethod
    def from_name(name: str, adapter_path: Optional[str] = None) -> "Model":
        if name.startswith("mlx://"):
            return MlxModel(name[6:], adapter_path=adapter_path)
        elif name.startswith("claude"):
            return AnthropicModel(name)
        elif name.startswith("gpt") or name.startswith("o1") or name.startswith("o3"):
            return OpenAIModel(name)
        else:
            raise ValueError(
                f"Cannot infer backend for model {name!r}. "
                "Prefix with 'mlx://' for local or use a known API model name."
            )


# ---------------------------------------------------------------------------
# mlx-lm backend
# ---------------------------------------------------------------------------

class MlxModel(Model):
    def __init__(self, model_path: str, adapter_path: Optional[str] = None):
        suffix = f"+{adapter_path}" if adapter_path else ""
        self.name = f"mlx://{model_path}{suffix}"
        self._model_path = model_path
        self._adapter_path = adapter_path
        self._loaded = False
        self._model = None
        self._tokenizer = None

    def _load(self):
        if self._loaded:
            return
        try:
            from mlx_lm import load
        except ImportError:
            raise RuntimeError(
                "mlx-lm is not installed. Install with: pip install mlx-lm"
            )
        logger.info(f"Loading mlx model: {self._model_path}")
        self._model, self._tokenizer = load(
            self._model_path, adapter_path=self._adapter_path
        )
        self._loaded = True

    def fix(
        self,
        spec: str,
        buggy_code: str,
        max_new_tokens: int = 1024,
        temperature: float = 0.0,
        mode: str = "fix",
    ) -> ModelResult:
        from mlx_lm import generate

        self._load()
        system, user = build_prompt(spec, buggy_code, mode)

        # Build chat-formatted prompt if tokenizer supports it
        if hasattr(self._tokenizer, "apply_chat_template"):
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ]
            prompt = self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            prompt = f"{system}\n\n{user}\n\nAssistant:"

        # Check for truncation — use model_max_length if available
        token_ids = self._tokenizer.encode(prompt)
        max_ctx = getattr(self._tokenizer, "model_max_length", None) or 32768
        # model_max_length is sometimes set to a sentinel 1e30 by HuggingFace
        if max_ctx > 1_000_000:
            max_ctx = 32768
        truncated = len(token_ids) > max_ctx
        if truncated:
            logger.warning(
                f"Input truncated: {len(token_ids)} tokens > {max_ctx} max. "
                f"Model: {self._model_path}"
            )

        t0 = time.monotonic()
        try:
            # mlx-lm >= 0.20 dropped the `temp` kwarg; default sampling is
            # already greedy (deterministic). Passing no sampler kwargs preserves
            # that default across versions.
            generate_kwargs: dict = {"max_tokens": max_new_tokens, "verbose": False}
            if temperature > 0.0:
                # Only pass temperature when non-zero; greedy is the default.
                generate_kwargs["temperature"] = temperature
            response = generate(
                self._model,
                self._tokenizer,
                prompt=prompt,
                **generate_kwargs,
            )
        except Exception as e:
            return ModelResult(
                model_name=self.name,
                prompt_version=PROMPT_VERSION,
                raw_response="",
                extracted_code=None,
                truncated=truncated,
                latency_s=time.monotonic() - t0,
                error=str(e),
            )

        latency = time.monotonic() - t0
        code = extract_verilog(response)
        conversation = [
            {"role": "user", "content": user},
            {"role": "assistant", "content": response},
        ]
        return ModelResult(
            model_name=self.name,
            prompt_version=PROMPT_VERSION,
            raw_response=response,
            extracted_code=code,
            truncated=truncated,
            latency_s=latency,
            conversation=conversation,
            system_prompt=system,
        )

    def continue_conversation(
        self,
        prev: ModelResult,
        feedback_msg: str,
        max_new_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> ModelResult:
        from mlx_lm import generate

        self._load()
        messages = [{"role": "system", "content": prev.system_prompt}]
        messages.extend(prev.conversation or [])
        messages.append({"role": "user", "content": feedback_msg})

        if hasattr(self._tokenizer, "apply_chat_template"):
            prompt = self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            hist = "\n\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages[1:])
            prompt = f"{messages[0]['content']}\n\n{hist}\n\nASSISTANT:"

        token_ids = self._tokenizer.encode(prompt)
        max_ctx = getattr(self._tokenizer, "model_max_length", None) or 32768
        if max_ctx > 1_000_000:
            max_ctx = 32768
        truncated = len(token_ids) > max_ctx

        t0 = time.monotonic()
        try:
            generate_kwargs: dict = {"max_tokens": max_new_tokens, "verbose": False}
            if temperature > 0.0:
                generate_kwargs["temperature"] = temperature
            response = generate(
                self._model, self._tokenizer, prompt=prompt, **generate_kwargs
            )
        except Exception as e:
            new_conv = list(prev.conversation or []) + [{"role": "user", "content": feedback_msg}]
            return ModelResult(
                model_name=self.name,
                prompt_version=PROMPT_VERSION,
                raw_response="",
                extracted_code=None,
                truncated=truncated,
                latency_s=time.monotonic() - t0,
                error=str(e),
                conversation=new_conv,
                system_prompt=prev.system_prompt,
            )

        latency = time.monotonic() - t0
        code = extract_verilog(response)
        new_conv = list(prev.conversation or []) + [
            {"role": "user", "content": feedback_msg},
            {"role": "assistant", "content": response},
        ]
        return ModelResult(
            model_name=self.name,
            prompt_version=PROMPT_VERSION,
            raw_response=response,
            extracted_code=code,
            truncated=truncated,
            latency_s=latency,
            conversation=new_conv,
            system_prompt=prev.system_prompt,
        )


# ---------------------------------------------------------------------------
# Anthropic backend
# ---------------------------------------------------------------------------

class AnthropicModel(Model):
    def __init__(self, model_name: str):
        self.name = model_name

    def fix(
        self,
        spec: str,
        buggy_code: str,
        max_new_tokens: int = 1024,
        temperature: float = 0.0,
        mode: str = "fix",
    ) -> ModelResult:
        try:
            import anthropic
        except ImportError:
            raise RuntimeError("anthropic package not installed")

        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY env var not set")

        client = anthropic.Anthropic(api_key=api_key)
        system, user = build_prompt(spec, buggy_code, mode)

        # Opus 4.7+ removed temperature/top_p/top_k parameters
        _no_temp = any(self.name.startswith(p) for p in ("claude-opus-4-7", "claude-opus-4-8"))
        create_kwargs: dict = {
            "model": self.name,
            "max_tokens": max_new_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        if not _no_temp:
            create_kwargs["temperature"] = temperature

        t0 = time.monotonic()
        try:
            msg = client.messages.create(**create_kwargs)
            response = msg.content[0].text
            truncated = msg.stop_reason == "max_tokens"
            if truncated:
                logger.warning(f"Output truncated (max_tokens) for model {self.name}")
        except Exception as e:
            return ModelResult(
                model_name=self.name,
                prompt_version=PROMPT_VERSION,
                raw_response="",
                extracted_code=None,
                truncated=False,
                latency_s=time.monotonic() - t0,
                error=str(e),
            )

        latency = time.monotonic() - t0
        code = extract_verilog(response)
        conversation = [
            {"role": "user", "content": user},
            {"role": "assistant", "content": response},
        ]
        return ModelResult(
            model_name=self.name,
            prompt_version=PROMPT_VERSION,
            raw_response=response,
            extracted_code=code,
            truncated=truncated,
            latency_s=latency,
            conversation=conversation,
            system_prompt=system,
        )

    def continue_conversation(
        self,
        prev: ModelResult,
        feedback_msg: str,
        max_new_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> ModelResult:
        try:
            import anthropic
        except ImportError:
            raise RuntimeError("anthropic package not installed")

        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY env var not set")

        client = anthropic.Anthropic(api_key=api_key)
        messages = list(prev.conversation or []) + [{"role": "user", "content": feedback_msg}]

        _no_temp = any(self.name.startswith(p) for p in ("claude-opus-4-7", "claude-opus-4-8"))
        create_kwargs: dict = {
            "model": self.name,
            "max_tokens": max_new_tokens,
            "system": prev.system_prompt or "",
            "messages": messages,
        }
        if not _no_temp:
            create_kwargs["temperature"] = temperature

        t0 = time.monotonic()
        try:
            msg = client.messages.create(**create_kwargs)
            response = msg.content[0].text
            truncated = msg.stop_reason == "max_tokens"
        except Exception as e:
            return ModelResult(
                model_name=self.name,
                prompt_version=PROMPT_VERSION,
                raw_response="",
                extracted_code=None,
                truncated=False,
                latency_s=time.monotonic() - t0,
                error=str(e),
                conversation=messages,
                system_prompt=prev.system_prompt,
            )

        latency = time.monotonic() - t0
        code = extract_verilog(response)
        new_conv = messages + [{"role": "assistant", "content": response}]
        return ModelResult(
            model_name=self.name,
            prompt_version=PROMPT_VERSION,
            raw_response=response,
            extracted_code=code,
            truncated=truncated,
            latency_s=latency,
            conversation=new_conv,
            system_prompt=prev.system_prompt,
        )


# ---------------------------------------------------------------------------
# OpenAI backend
# ---------------------------------------------------------------------------

class OpenAIModel(Model):
    def __init__(self, model_name: str):
        self.name = model_name

    def fix(
        self,
        spec: str,
        buggy_code: str,
        max_new_tokens: int = 1024,
        temperature: float = 0.0,
        mode: str = "fix",
    ) -> ModelResult:
        try:
            from openai import OpenAI
        except ImportError:
            raise RuntimeError("openai package not installed")

        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY env var not set")

        client = OpenAI(api_key=api_key)
        system, user = build_prompt(spec, buggy_code, mode)

        t0 = time.monotonic()
        try:
            resp = client.chat.completions.create(
                model=self.name,
                max_tokens=max_new_tokens,
                temperature=temperature,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
            response = resp.choices[0].message.content
            truncated = resp.choices[0].finish_reason == "length"
            if truncated:
                logger.warning(f"Output truncated (length) for model {self.name}")
        except Exception as e:
            return ModelResult(
                model_name=self.name,
                prompt_version=PROMPT_VERSION,
                raw_response="",
                extracted_code=None,
                truncated=False,
                latency_s=time.monotonic() - t0,
                error=str(e),
            )

        latency = time.monotonic() - t0
        code = extract_verilog(response)
        return ModelResult(
            model_name=self.name,
            prompt_version=PROMPT_VERSION,
            raw_response=response,
            extracted_code=code,
            truncated=truncated,
            latency_s=latency,
        )
