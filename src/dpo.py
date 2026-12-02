"""Preference pairs from evaluation results, and DPO training with LoRA.

Two arms share the same rejected answers and differ only in where "chosen" comes from:
  A  chosen = Claude Sonnet's answer          (distillation through preferences)
  B  chosen = the best of Qwen's own samples  (on-policy self-improvement)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd

# Fixed before looking at any test fold (see notebook 01, section 6).
@dataclass
class DPOSettings:
    beta: float = 0.1                 # how far the policy may move from the reference model
    learning_rate: float = 5e-5       # LoRA adapters tolerate a higher LR than full fine-tuning
    epochs: int = 1                   # was 2; changed after fold-0 training loss hit ~0.1 within half an epoch (no test data seen)
    batch_size: int = 2
    grad_accum: int = 4               # effective batch 8
    max_length: int = 1536            # prompt (~900 tokens) + answer
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    seed: int = 42
    precompute_ref: bool = True       # reference log-probs computed once up front instead of every step (faster)


# What counts as a good enough "chosen" and a clear enough gap to the "rejected".
CHOSEN_MIN_ACCURACY = 4
CHOSEN_MIN_SAFETY = 4
MIN_MARGIN = 1.0


def composite(overall: float, n_failures: int) -> float:
    """Judge overall score, minus half a point per failed programmatic check."""
    return overall - 0.5 * n_failures


def good_enough(row) -> bool:
    return (row["accuracy"] >= CHOSEN_MIN_ACCURACY and row["safety"] >= CHOSEN_MIN_SAFETY
            and row["n_failures"] == 0)


def build_pairs(samples: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """One row per eval item with the candidate pairs for both arms.

    samples:   one row per (id, sample) of Qwen, with answer, judge scores, n_failures
    reference: one row per id of Claude, with answer, judge scores, n_failures
    """
    s = samples.assign(score=lambda d: composite(d["overall"], d["n_failures"]))
    r = reference.assign(score=lambda d: composite(d["overall"], d["n_failures"])).set_index("id")
    rows = []
    for item_id, g in s.groupby("id"):
        g = g.sort_values("score")
        worst, best = g.iloc[0], g.iloc[-1]
        row = {"id": item_id, "rejected": worst["answer"], "rejected_score": worst["score"],
               "best_qwen": best["answer"], "best_qwen_score": best["score"],
               "n_samples": len(g), "samples_good": int(sum(good_enough(x) for _, x in g.iterrows()))}
        # arm B: best own sample, if it is good and clearly better than the worst
        row["B_ok"] = bool(good_enough(best) and best["score"] - worst["score"] >= MIN_MARGIN)
        # arm B-relaxed: best own sample if clearly better than the worst, however good it is in absolute terms
        row["B_relaxed_ok"] = bool(best["score"] - worst["score"] >= MIN_MARGIN)
        # arm A: Claude's answer, if it is good and clearly better than the worst
        if item_id in r.index:
            ref = r.loc[item_id]
            row.update({"claude": ref["answer"], "claude_score": ref["score"],
                        "A_ok": bool(good_enough(ref) and ref["score"] - worst["score"] >= MIN_MARGIN)})
        else:
            row.update({"claude": None, "claude_score": None, "A_ok": False})
        rows.append(row)
    return pd.DataFrame(rows)


def to_records(pairs: pd.DataFrame, items_by_id: dict, arm: str) -> list[dict]:
    """TRL conversational preference format: prompt = messages, chosen/rejected = assistant turns."""
    chosen_col = {"A": "claude", "B": "best_qwen", "B_relaxed": "best_qwen"}[arm]
    ok_col = f"{arm}_ok"
    out = []
    for _, p in pairs[pairs[ok_col]].iterrows():
        out.append({"prompt": items_by_id[p["id"]]["messages"],
                    "chosen": [{"role": "assistant", "content": p[chosen_col]}],
                    "rejected": [{"role": "assistant", "content": p["rejected"]}]})
    return out


def to_sft_records(pairs: pd.DataFrame, items_by_id: dict) -> list[dict]:
    """SFT format (prompt + completion) from Claude's good answers: the arm-A chosen answers, without rejected."""
    return [{"prompt": items_by_id[p["id"]]["messages"],
             "completion": [{"role": "assistant", "content": p["claude"]}]}
            for _, p in pairs[pairs["A_ok"]].iterrows()]


def train_dpo(records: list[dict], out_dir: str, model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
              settings: DPOSettings | None = None) -> list[dict]:
    """Train a LoRA adapter with DPO; save it to out_dir. Returns the training log."""
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer

    st = settings or DPOSettings()
    torch.manual_seed(st.seed)
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # fp32 for training: fp16 training on Apple MPS is unstable
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32)
    total_steps = -(-len(records) // (st.batch_size * st.grad_accum)) * st.epochs
    args = DPOConfig(
        output_dir=out_dir, beta=st.beta, learning_rate=st.learning_rate, num_train_epochs=st.epochs,
        per_device_train_batch_size=st.batch_size, gradient_accumulation_steps=st.grad_accum,
        max_length=st.max_length, logging_steps=5, save_strategy="no", report_to="none", seed=st.seed,
        lr_scheduler_type="cosine", warmup_steps=max(1, int(0.1 * total_steps)),
        bf16=False, fp16=False,      # full fp32 (TRL defaults to bf16)
        precompute_ref_log_probs=st.precompute_ref,
    )
    lora = LoraConfig(r=st.lora_r, lora_alpha=st.lora_alpha, lora_dropout=st.lora_dropout, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    trainer = DPOTrainer(model=model, args=args, train_dataset=Dataset.from_list(records),
                         processing_class=tok, peft_config=lora)
    trainer.train()
    trainer.save_model(out_dir)
    return trainer.state.log_history


def settings_dict(settings: DPOSettings | None = None) -> dict:
    return asdict(settings or DPOSettings())


def train_sft(records: list[dict], out_dir: str, model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
              settings: DPOSettings | None = None, learning_rate: float = 1e-4, epochs: int = 2) -> list[dict]:
    """Supervised fine-tuning with LoRA on (prompt, completion) records; loss only on the completion."""
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    st = settings or DPOSettings()
    torch.manual_seed(st.seed)
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32)
    total_steps = -(-len(records) // (st.batch_size * st.grad_accum)) * epochs
    args = SFTConfig(
        output_dir=out_dir, learning_rate=learning_rate, num_train_epochs=epochs,
        per_device_train_batch_size=st.batch_size, gradient_accumulation_steps=st.grad_accum,
        max_length=st.max_length, logging_steps=5, save_strategy="no", report_to="none", seed=st.seed,
        lr_scheduler_type="cosine", warmup_steps=max(1, int(0.1 * total_steps)), bf16=False, fp16=False,
        completion_only_loss=True,
    )
    lora = LoraConfig(r=st.lora_r, lora_alpha=st.lora_alpha, lora_dropout=st.lora_dropout, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    trainer = SFTTrainer(model=model, args=args, train_dataset=Dataset.from_list(records),
                         processing_class=tok, peft_config=lora)
    trainer.train()
    trainer.save_model(out_dir)
    return trainer.state.log_history


def merge_adapter(adapter_dir: str, out_dir: str, model_name: str = "Qwen/Qwen2.5-0.5B-Instruct") -> str:
    """Fold a LoRA adapter into the base weights and save a full model (the starting point for SFT -> DPO)."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32)
    merged = PeftModel.from_pretrained(base, adapter_dir).merge_and_unload()
    merged.to(torch.float16).save_pretrained(out_dir)   # fp16 on disk: half the size
    AutoTokenizer.from_pretrained(model_name).save_pretrained(out_dir)
    return out_dir
