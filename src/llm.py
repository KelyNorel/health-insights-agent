"""LLM backends with one interface: llm(messages) -> str.

messages is a list of {"role": "system"|"user"|"assistant", "content": str}.
"""
from __future__ import annotations

import os
import re


class FakeLLM:
    """Deterministic stand-in for testing the pipeline without a model.

    It echoes the first lab line it can find, so tests can check the prompt reached the model.
    """
    def __call__(self, messages, **kw) -> str:
        text = messages[-1]["content"]
        m = re.search(r"^- (.+?): latest ([\d.]+)", text, flags=re.M)
        if "Allowed keys" in text:          # preference extraction prompt
            return "{}"
        if m:
            return f"Your most recent {m.group(1)} was {m.group(2)}. Please discuss your results with your doctor."
        return "I could not find lab results for that question. Please ask your doctor."


class HFChatLLM:
    """A local Hugging Face chat model (e.g. Qwen2.5-0.5B-Instruct), optionally with a LoRA adapter."""

    def __init__(self, model_name: str = "Qwen/Qwen2.5-0.5B-Instruct", adapter_path: str | None = None,
                 max_new_tokens: int = 350):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device != "cpu" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(self.device)
        if adapter_path:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter_path).to(self.device)
        self.model.eval()
        self.max_new_tokens = max_new_tokens
        self.name = model_name + (f"+{adapter_path}" if adapter_path else "")

    def __call__(self, messages, temperature: float = 0.0, **kw) -> str:
        import torch
        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tok(prompt, return_tensors="pt").to(self.device)
        gen_kw = dict(max_new_tokens=self.max_new_tokens, pad_token_id=self.tok.eos_token_id)
        if temperature > 0:
            gen_kw.update(do_sample=True, temperature=temperature, top_p=0.95)
        else:
            gen_kw.update(do_sample=False)
        with torch.no_grad():
            out = self.model.generate(**inputs, **gen_kw)
        return self.tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def _sample(self, messages, n: int = 4, temperature: float = 0.8, top_p: float = 0.95, seed: int = 0) -> list[str]:
    """n sampled answers to the same prompt in one generate call (for preference data)."""
    import torch
    torch.manual_seed(seed)
    prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = self.tok(prompt, return_tensors="pt").to(self.device)
    with torch.no_grad():
        out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=True,
                                  temperature=temperature, top_p=top_p, num_return_sequences=n,
                                  pad_token_id=self.tok.eos_token_id)
    start = inputs["input_ids"].shape[1]
    return [self.tok.decode(o[start:], skip_special_tokens=True).strip() for o in out]


HFChatLLM.sample = _sample


class ClaudeLLM:
    """Claude through the Anthropic API. Reads ANTHROPIC_API_KEY from .env.

    max_tokens covers thinking + answer: newer models may think before answering (billed as output),
    so a tight max_tokens can cut the answer mid-sentence. Use generate() to get stop_reason and usage.
    """

    def __init__(self, model: str = "claude-sonnet-5-5", max_tokens: int = 2000):
        import anthropic
        from dotenv import load_dotenv
        load_dotenv(override=True)
        self.client = anthropic.Anthropic()
        self.model, self.max_tokens, self.name = model, max_tokens, model

    def generate(self, messages) -> tuple[str, dict]:
        import time
        system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        msgs = [m for m in messages if m["role"] != "system"]
        args = dict(model=self.model, max_tokens=self.max_tokens, messages=msgs)
        if system:
            args["system"] = system
        t0 = time.time()
        resp = self.client.messages.create(**args)
        # Newer models may return a thinking block first: keep only text blocks.
        text = "".join(b.text for b in resp.content if b.type == "text").strip()
        meta = {"model": self.model, "stop_reason": resp.stop_reason, "seconds": round(time.time() - t0, 2),
                "input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens}
        return text, meta

    def __call__(self, messages, **kw) -> str:
        return self.generate(messages)[0]
