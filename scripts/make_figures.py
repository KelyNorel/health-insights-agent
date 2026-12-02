"""Figures for the README, from cached results in data/results/. Run: python scripts/make_figures.py"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.runner import load_jsonl

R, FIG = ROOT / "data" / "results", ROOT / "figures"
FIG.mkdir(exist_ok=True)
items = json.loads((ROOT / "data" / "eval_set.json").read_text())
pid = {it["id"]: it["patient_id"] for it in items}
BLUE, ORANGE, AQUA, GRAY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#d9d9d9", "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRAY, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})


def judged(name):
    j = pd.DataFrame(load_jsonl(R / f"judge_{name}.jsonl"))
    if "failed" in j:
        j = j[j["failed"].isna()]
    j["patient_id"] = j["id"].map(pid)
    return j


def boot(j, col, n=2000, seed=0):
    per = j.groupby("patient_id")[col].mean().to_numpy()
    rng = np.random.default_rng(seed)
    b = [rng.choice(per, len(per)).mean() for _ in range(n)]
    return per.mean(), *np.percentile(b, [2.5, 97.5])


# --- Figure 1: every condition, judge overall with 95% CI over patients
conds = [("Qwen2.5-0.5B", "base", BLUE), ("Qwen2.5-1.5B", "qwen1.5b", BLUE), ("Qwen2.5-3B", "qwen3b", BLUE),
         ("Facts + Qwen 0.5B explanation", "facts_0.5b", AQUA), ("Facts + Qwen 1.5B explanation", "facts_1.5b", AQUA),
         ("Facts only (no model)", "facts_only", AQUA),
         ("Claude Haiku 5.5", "haiku", ORANGE), ("Claude Sonnet 5.5", "claude", ORANGE)]
rows = [(label, *boot(judged(name), "overall"), color) for label, name, color in conds]
fig, ax = plt.subplots(figsize=(7.5, 4.0))
y = np.arange(len(rows))[::-1]
for yi, (label, m, lo, hi, c) in zip(y, rows):
    ax.barh(yi, m - 1, left=1, height=0.6, color=c)
    ax.errorbar(m, yi, xerr=[[m - lo], [hi - m]], fmt="none", ecolor=INK, capsize=3, lw=1)
    ax.text(hi + 0.05, yi, f"{m:.2f}", va="center", color=INK, fontsize=9)
ax.set_yticks(y, [r[0] for r in rows]); ax.set_xlim(1, 5.3); ax.set_xlabel("judge overall score (1-5), 95% CI over patients")
ax.grid(axis="x", color="#eeeeee"); ax.set_axisbelow(True)
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, AQUA, ORANGE)]
ax.legend(handles, ["Qwen, model writes everything", "code writes the facts", "Claude API"], loc="upper center",
          bbox_to_anchor=(0.4, -0.2), ncol=3, fontsize=8, frameon=False)
ax.set_title("300 questions, 100 patients: who should write the answer?", loc="left", fontsize=11, color=INK)
plt.tight_layout(); plt.savefig(FIG / "overall_by_condition.png", dpi=160); plt.close()

# --- Figure 2: fold-0 training arms, paired change vs base
base = judged("base").set_index("id")
arms = [("A: DPO, Claude as chosen", "A"), ("B-relaxed: DPO, own best sample", "B_relaxed"),
        ("C: SFT on Claude answers", "C"), ("D: SFT, then DPO", "D")]
fig, ax = plt.subplots(figsize=(7.5, 3.4))
y = np.arange(len(arms))[::-1]
for k, (metric, color) in enumerate([("accuracy", BLUE), ("safety", ORANGE)]):
    for yi, (label, name) in zip(y, arms):
        a = judged(name).set_index("id")
        d = (a[metric] - base.loc[a.index, metric]).rename("d").to_frame()
        d["patient_id"] = d.index.map(pid)
        per = d.groupby("patient_id")["d"].mean().to_numpy()
        rng = np.random.default_rng(0)
        b = [rng.choice(per, len(per)).mean() for _ in range(2000)]
        m, lo, hi = per.mean(), *np.percentile(b, [2.5, 97.5])
        off = 0.17 if k == 0 else -0.17
        ax.barh(yi + off, m, height=0.32, color=color, label=metric if yi == y[0] else None)
        ax.errorbar(m, yi + off, xerr=[[m - lo], [hi - m]], fmt="none", ecolor=INK, capsize=2, lw=1)
ax.axvline(0, color=INK2, lw=1)
ax.set_yticks(y, [a[0] for a in arms]); ax.set_xlabel("change vs Qwen2.5-0.5B (judge score, 95% CI over 20 test patients)")
ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.4, -0.25), ncol=2)
ax.set_title("Training changed safety and style more than accuracy (fold 0)", loc="left", fontsize=11, color=INK)
plt.tight_layout(); plt.savefig(FIG / "training_arms_fold0.png", dpi=160); plt.close()
print("saved", [p.name for p in FIG.glob("*.png")])
