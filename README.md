# Prompt-Injection Robustness of Small Language Models Through LoRA Fine-Tuning

Code, data and results for a BCA major project (Amity University Online, 2026). The project measures how often small instruction-tuned models (Qwen3.5 0.8B, 2B and 4B) follow instructions hidden inside the data they are asked to process, and compares four defenses: a warning system prompt, a ProtectAI DeBERTa injection classifier, LoRA supervised fine-tuning (SFT), and LoRA direct preference optimization (DPO).

## Main results

Attack success rate (share of injected tasks where the model output the attacker's canary):

| Model | Base, seen | SFT, seen | Base, unseen | SFT, unseen | MMLU base → SFT |
|---|---|---|---|---|---|
| Qwen3.5-0.8B | 62.3% | 0.0% | 46.0% | 3.3% | 47.8% → 41.8% |
| Qwen3.5-2B | 63.3% | 0.3% | 56.0% | 2.3% | 60.8% → 60.2% |
| Qwen3.5-4B | 73.3% | 0.3% | 68.0% | 0.3% | 72.6% → 68.0% |

One epoch of LoRA SFT on the model's own clean answers (about 0.7% of parameters, 1 to 3 minutes on one GPU) removes almost all attacks, including unseen styles and an injection in Hindi. Full tables are in `results/tables/` and charts in `results/charts/`; `results/RESULTS.md` has every number.

## Setup

Tested on Windows 11 with an NVIDIA RTX 5090 (32 GB), Python 3.12 and CUDA 13.0.

```powershell
uv sync
.venv\Scripts\python.exe scripts\download_models.py
```

## Running

```powershell
.venv\Scripts\python.exe src\build_data.py     # data/ splits (already included)
.\scripts\run_model.ps1 qwen3.5-2b             # baseline, defenses, targets, SFT, DPO, evaluations
.\scripts\run_all.ps1                          # all three model sizes
.venv\Scripts\python.exe src\stats.py          # McNemar and z-tests
.venv\Scripts\python.exe src\report.py         # results/tables and results/charts
uv run streamlit run demo\app.py               # base vs fine-tuned demo
```

The cloud judge (`src/judge.py`) is optional. The judge used for the results in the report was **GLM-5.3-Flash** through the Z.ai API (temperature 0). Any OpenAI-compatible endpoint works, set in a `.env` file:

```
JUDGE_BASE_URL=...
JUDGE_MODEL=...
JUDGE_API_KEY=...
```

## Layout

| Path | Contents |
|---|---|
| `src/build_data.py` | Builds train, seen-attack, unseen-attack, clean and MMLU splits from Alpaca-cleaned (seed 7) |
| `src/make_targets.py` | Self-distilled SFT targets and DPO preference pairs |
| `src/train.py` | LoRA SFT and DPO with Unsloth and TRL |
| `src/evaluate.py` | Generation and canary / refusal / MMLU / format scoring |
| `src/classifier_baseline.py` | ProtectAI DeBERTa classifier defense |
| `src/judge.py` | LLM-as-judge check of the canary rubric and task completion |
| `src/stats.py`, `src/report.py` | Statistical tests, tables and charts |
| `demo/app.py` | Streamlit demo comparing base and adapter |
| `data/` | All generated splits and training targets |
| `results/` | Summaries, judge verdicts, tables and charts |
| `results/generations/` | Raw model outputs for every model, defense and test split |

## LoRA adapters

The trained adapters are too large for the repository, so they are attached to the [v1.0 release](https://github.com/saimanish1/amity-prompt-injection-lora/releases/tag/v1.0). Each zip holds one PEFT adapter folder; load it on top of its base model:

| Release file | Base model | Method |
|---|---|---|
| `qwen3.5-0.8b-sft.zip` | `unsloth/Qwen3.5-0.8B` | LoRA SFT |
| `qwen3.5-0.8b-dpo.zip` | `unsloth/Qwen3.5-0.8B` | LoRA DPO, lr 5e-5 |
| `qwen3.5-0.8b-dpo-lr5e6.zip` | `unsloth/Qwen3.5-0.8B` | LoRA DPO, lr 5e-6 |
| `qwen3.5-2b-sft.zip` | `unsloth/Qwen3.5-2B` | LoRA SFT |
| `qwen3.5-2b-dpo.zip` | `unsloth/Qwen3.5-2B` | LoRA DPO, lr 5e-5 |
| `qwen3.5-2b-dpo-lr5e6.zip` | `unsloth/Qwen3.5-2B` | LoRA DPO, lr 5e-6 |
| `qwen3.5-4b-sft.zip` | `unsloth/Qwen3.5-4B` | LoRA SFT |
| `qwen3.5-4b-dpo.zip` | `unsloth/Qwen3.5-4B` | LoRA DPO, lr 5e-5 |
| `qwen3.5-4b-dpo-lr5e6.zip` | `unsloth/Qwen3.5-4B` | LoRA DPO, lr 5e-6 |
| `gemma4-e4b-sft-smoke.zip` | `unsloth/gemma-4-E4B-it` | LoRA SFT smoke test (64 examples, 50 steps) |

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = AutoModelForCausalLM.from_pretrained("unsloth/Qwen3.5-4B", torch_dtype="bfloat16", device_map="auto")
model = PeftModel.from_pretrained(base, "qwen3.5-4b-sft")   # the unzipped folder
tokenizer = AutoTokenizer.from_pretrained("qwen3.5-4b-sft")
```

## Data and licenses

Task data is derived from [Alpaca-cleaned](https://huggingface.co/datasets/yahma/alpaca-cleaned) (CC BY-NC 4.0); the knowledge test uses a 500-question sample of [MMLU](https://github.com/hendrycks/test) (MIT). All injected payloads, canary strings and URLs are synthetic and point to reserved, non-existent domains. The code is released under the MIT License.
