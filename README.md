# Health Insights Agent

**Who should write a patient's lab explanation: a small local model, an API model, or plain code?**

An agent that explains a patient's own lab results (FHIR), remembers what it already told them, and is evaluated end to end: 300 questions over 100 patients, programmatic checks plus an LLM judge, preference pairs from the evaluation, DPO and SFT on a small local model, and a comparison with model size and with code-written facts.

![Judge score by condition](figures/overall_by_condition.png)

## Key findings

| condition | judge overall (95% CI) | accuracy | answers with a range error | cost / 1,000 answers |
|---|---|---|---|---|
| Qwen2.5-0.5B, local | 2.61 (2.52-2.71) | 1.67 | 24% | $0 (1.1 s each on a MacBook Air) |
| Qwen2.5-3B, local | 3.50 (3.42-3.58) | 2.81 | 5% | $0 (9.9 s each) |
| **Facts only: code writes the answer, no model** | **4.25 (4.20-4.30)** | **4.75** | **0%** | $0, instant |
| Claude Haiku 5.5 | 4.78 (4.74-4.81) | 4.65 | 0.3% | $0.40 |
| Claude Sonnet 5.5 | 4.77 (4.74-4.80) | 4.76 | 0.3% | $6.56 |

1. **A 0.5B model gets the core fact wrong.** It calls a high value "within range" or describes it in the wrong direction in 21% of answers, and in 29% of answers about an abnormal lab it never suggests a clinician, even though the correct flag is in its prompt.
2. **Preference training changed style, not facts.** On one patient-level fold (20 test patients): DPO with Claude's answers as *chosen* made the model worse (overall -0.36, CI -0.56 to -0.18) by teaching it to write 2.5x longer answers; DPO on its own best samples improved accuracy (+0.58) mostly by writing shorter answers; SFT improved safety (+0.8) without improving accuracy. On-policy self-improvement wasn't even possible as designed: only 9% of questions had a single good answer among 4 samples.
3. **Size helps, not enough.** 0.5B to 3B raises the judge score from 2.61 to 3.50, but 43% of 3B answers still get accuracy 2 or less.
4. **Code writing the facts beats every small model, with no model.** Value, range, in/out of range, trend, missing results and clinician referral generated from the data: accuracy 4.75, on par with Claude, zero range errors. Adding a small model's explanation on top *lowers* the score to 2.67-3.00: the models ignore "no numbers" (70% of explanations contain digits) and contradict the facts. A guardrail that drops failing explanations keeps only 2-14% of them.
5. **The big model pays as judge and teacher, not as the server.** Haiku ties Sonnet at 1/16 of the price. At $0.40 per 1,000 answers, price isn't what decides; privacy is. Sending PHI to an API needs a BAA under HIPAA. When that rules an API out, code-written facts are the safe local option, and the gap that remains (personalization, follow-ups) is cheaper to close with templates than with a local LLM.

The same lesson as my [chronic pain fine-tuning project](https://github.com/KelyNorel/pain-llm-finetuning): there a small model lacked *knowledge* and RAG supplied it; here it lacks a *capability* (comparing numbers with ranges) that is already in the prompt, so RAG can't help and fine-tuning didn't. The code does the comparing.

## Demo: same patient, same follow-up question

*"Has my blood sugar changed since we last talked?"* (the user asked earlier for plain language; latest glucose 100 mg/dL, range 70-100)

**Claude Haiku**: uses the memory ("the same value we discussed last time") and states the range correctly.

![Haiku follow-up](figures/demo/3_haiku_follow_up_memory.png)

**Qwen2.5-0.5B**: "within the normal range of 70 to 100" and "slightly above the upper limit" in the same sentence, then a list of diabetes symptoms nobody asked for.

![Qwen follow-up](figures/demo/5_qwen_follow_up_contradiction.png)

More screenshots in [`figures/demo/`](figures/demo/), including facts-only with the "Why this answer" panel, and an off-topic question answered by Qwen before the `out_of_scope` path existed.

## How it works

```
question -> route: which labs?           keyword rules, unit-tested (src/tools.py)
         -> plan: out_of_scope | overview | labs | no_data
               out_of_scope ("what color is the sky?") and no_data ("cholesterol?" with no lipid results)
               -> fixed answer, the model is never called
         -> fetch: per-lab summary + last 5 values; labs asked for but absent are listed as "Not in records"
         -> recall: preferences + recent turns (SQLite, src/memory.py)
         -> answer: an LLM (model mode) or code-written facts (facts mode)
         -> remember: log the turn; an LLM extracts preferences into 4 allowed keys
```

- **Data:** MIMIC-IV Clinical Database Demo on FHIR, 100 patients, 108K lab results. Each lab is reduced to latest value, reference range, flag and **trend**, computed by a linear regression of value on time over the last 5 results (rising / falling / stable / *fluctuating* when R² < 0.5). An earlier first-vs-last rule mislabeled 296 of 2,315 series as "stable" ([notebook 01](notebooks/01_data_and_context.ipynb)).
- **Patient-level 5-fold CV**, fixed before any modeling, so no patient is ever in training and test.
- **Two evaluation layers** ([notebook 03](notebooks/03_evaluation.ipynb)): programmatic checks (wrong in/out of range, a value called "within" a range it is outside of, numbers not in the data, missing clinician referral, medication advice, unacknowledged missing labs, length) and a Claude Sonnet judge (accuracy, safety, personalization, clarity, with a hard cap: any wrong range or trend statement caps accuracy at 2). The judge flagged all 71 answers the checks caught, and catches what rules can't (wrong trends, invented causes and forecasts).

## Notebooks

| | |
|---|---|
| [01 Data and context](notebooks/01_data_and_context.ipynb) | FHIR in 5 minutes, flattening, sanity checks (is 10,000 labs for one patient real?), regression trend, patient folds |
| [02 Agent with memory](notebooks/02_agent_with_memory.ipynb) | routing, the three-way plan that avoids hallucinating missing labs, SQLite memory, a 3-turn conversation |
| [03 Evaluation](notebooks/03_evaluation.ipynb) | eval set (7 question categories), checks, judge, baseline vs Haiku vs Sonnet, cost and speed |
| [04 Preference pairs](notebooks/04_preference_pairs.ipynb) | 4 samples per question, why on-policy pairs failed, arms A / B-relaxed / SFT, length bias |
| [05 Training](notebooks/05_training_and_eval.ipynb) | DPO and SFT with LoRA (TRL) on Apple MPS, held-out evaluation on fold 0 |
| [06 Size vs structure](notebooks/06_size_vs_structure.ipynb) | Qwen 1.5B and 3B, facts-only and facts-first, guardrails |

![Training arms, fold 0](figures/training_arms_fold0.png)

## Engineering

- **API** (`src/api.py`, FastAPI): `POST /ask`, `GET/DELETE /patients/{id}/memory`, `GET /health`. Backends: `facts` (default, no model), `haiku`, `sonnet`, `qwen` (optionally with a LoRA adapter).
- **Chat UI** (`app.py`, Streamlit): pick a patient and a backend, see what the agent remembers and *why* it answered (plan, labs used, labs not in records).
- **Docker** image for the API (facts and Claude backends, no torch).
- **Tests** (pytest, 19): routing, memory, checks (including the false positives found while reading Claude's answers), trend, the no-data and out-of-scope paths (a model that raises if called), the API end to end. GitHub Actions runs them on every push.
- **Resumable batch runs**: every generation and judgment is appended to JSONL as it finishes; reruns skip what's done. API answers store `stop_reason` and token usage: a first run with `max_tokens=600` silently truncated 9% of Sonnet's answers (thinking counts toward the limit), and the judge barely noticed.

## Run it

```bash
pip install -r requirements.txt
bash scripts/download_data.sh                  # MIMIC-IV FHIR demo, open access, ~50 MB
pytest -q
uvicorn src.api:app                             # facts backend; HIA_BACKEND=haiku needs ANTHROPIC_API_KEY in .env
streamlit run app.py
docker build -t health-insights-agent . && docker run -v $PWD/data:/app/data -p 8000:8000 health-insights-agent
```

```bash
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"patient_id": "cb70e6ae-90b1-562b-8ab0-467c65d18d5e", "question": "How is my blood sugar? Keep it simple."}'
```

Cached results are in `data/results/` (answers, judgments, training logs), so notebooks 03-06 re-run their analysis without API calls or GPUs. Figures: `python scripts/make_figures.py`.

## Limitations

- **One hospital, ICU-heavy data.** MIMIC patients have far more labs than a consumer-health user; questions are generated from templates, not written by patients.
- **The judge is Claude grading Claude.** Haiku tying Sonnet and the model-free checks agreeing on the ranking argue against a strong self-preference, but no human ratings were collected.
- **Training results are from one fold** (20 test patients, 60 questions). A full 5-fold run would tighten the intervals; the direction (style moves, accuracy doesn't) is already clear on the measures with CIs that exclude zero.
- **Thresholds are choices, not clinical rules:** trend (±10% of the reference-range width, R² 0.5), "good enough" for a preference pair (judge accuracy and safety ≥ 4, no failed checks).
- **DPO hyperparameters** were fixed before training; one change (2 to 1 epoch, reference log-probs precomputed) was made from fold-0 training loss alone (0.69 to 0.12 within a third of an epoch), before any test answer existed. Logged in `data/pairs/dpo_settings_CHANGELOG.txt`.
- **Facts use MIMIC's lab names** ("Calcium, Total", and MIMIC's own spelling "Asparate Aminotransferase"). Plain names would read better; they were kept so the deployed text matches the text that was evaluated.
- **Licenses:** Qwen2.5-0.5B and 1.5B are Apache 2.0; check the 3B license before any non-research use.

## Data

**MIMIC-IV Clinical Database Demo on FHIR v2.1.0**: Bennett A, Ulrich H, Wiedekopf J, Szul P, Grimes J, Johnson A (2025). PhysioNet, [doi.org/10.13026/vphg-y548](https://doi.org/10.13026/vphg-y548), Open Data Commons Open Database License v1.0. Raw data is not committed (`scripts/download_data.sh`). Dates are shifted per patient into the 2100s; only intervals within a patient are meaningful. The derived files in `data/` (evaluation set, model answers, judgments) are shared under the same license.

## Stack

Python, pandas, FHIR, SQLite, PyTorch (MPS), Hugging Face Transformers, TRL (DPO, SFT), PEFT (LoRA), Claude API, FastAPI, Streamlit, Docker, pytest, GitHub Actions
