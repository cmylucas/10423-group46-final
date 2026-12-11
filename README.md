# Fine-Tuning Fast-DetectGPT to Detect AI-Written Student Essays (10-423, Group 46)
Krish Agarwal, Anagh Sangavarapu, Lucas Choi

## What each file does

| File | Purpose | Summary section |
|---|---|---|
| `run_exp1.sh`, `fast_detect_gpt_fix.patch`, `experiment1.ipynb` | Exp. 1: replicate Fast-DetectGPT on the authors' ChatGPT/GPT-4 data (the patch fixes one line in the authors' `fast_detect_gpt.py`) | 5 (Setup), App. Table 3 |
| `experiment2.ipynb` | DAIGT v2 download, de-duplication, calibration/train/dev/test split, English-learner matching to PERSUADE 2.0, baseline evaluation | 2, 5 |
| `score_daigt.py` | Exp. 2 baseline scorer: one forward pass gives Fast-DetectGPT, likelihood and log-rank (one- or two-model setting) | 4, 5 |
| `gen_pairs.py` | Llama-3.1-8B polishes training student essays into same-essay pairs; length filter | 4 |
| `train_dpo.py` | DPO + LoRA tuning of GPT-Neo-2.7B on the pairs (optional assignment prompt) | 4 |
| `score.py` | General scorer: any detector (base or LoRA adapter, optional assignment prefix, optional frozen sampler) on any CSV | 4, 5 |
| `gen_newmodel.py` | Test essays from Gemma-2-9B and Phi-3.5-mini | 2, 5 |
| `gen_rewrites.py` | Disguises on 1,000 AI essays (typos, Qwen2.5-7B paraphrase, 8 student-style rewrites) and validity measures | 4, 5 |
| `rewriters_exp.py`, `run_rewriters.sh` | Rewriter study: 4 more rewriting models, scoring, tables and chart | 5 (Q4), App. Table 6 |
| `deberta.py` | Supervised DeBERTa-v3 reference detector | 4, 5 |
| `eval.py` | Evaluation: cutoff at 1% false alarms, caught at 1%, AUROC, bootstrap intervals, seen/unseen and English-learner breakdowns, attacks and best of k | 5 |
| `eval_dev.py` | Independent evaluation used for the learning-rate sweep (checks `eval.py`) | 5 |
| `analysis.py` | Computes every number and figure in the final executive summary from the score files | 5 |

**External code:** the Fast-DetectGPT authors' repository (https://github.com/baoguangsheng/fast-detect-gpt), cloned to `/workspace/fast-detect-gpt`. We use their `model.py` and `get_sampling_discrepancy_analytic` (Eq. 1), and their `scripts/fast_detect_gpt.py` for Exp. 1. Libraries: Hugging Face `transformers`, TRL, PEFT, vLLM, sentence-transformers.

## How to run (RunPod, one RTX PRO 4500, network volume at `/workspace`)

Install: `pip install -r requirements.txt`, keeping `transformers<5` and the image's torch. Clone the authors' repo to `/workspace/fast-detect-gpt` and apply the patch.

1. **Replication:** `bash run_exp1.sh`
2. **Data and split:** run `experiment2.ipynb` (needs a Kaggle token). It writes `/workspace/data/daigt_splits.csv`, which we then gzipped to `shared/daigt_splits.csv.gz`, together with `shared/assignments.csv` (assignment text and the 10 seen / 5 unseen assignments, seed 0). Every later step uses these.
3. **Baselines:** `python score_daigt.py --setting one --out scores_one.csv` (also `--setting two`, `--max_tokens 128`)
4. **Training pairs:** `python gen_pairs.py --per_asg 450`
5. **New-model essays:** `python gen_newmodel.py --model google/gemma-2-9b-it --tag gemma`, then the same with `microsoft/Phi-3.5-mini-instruct --tag phi`, then `python gen_newmodel.py --merge`
6. **Disguises:** `python gen_rewrites.py --phase generate`, then `python gen_rewrites.py --phase score`
7. **Learning-rate sweep:** `python train_dpo.py --name lr5e-5 --lr 5e-5 --n_pairs 1000 --epochs 1` (also 1e-5 and 5e-6), scored on calibration and dev with `score.py`, evaluated with `eval_dev.py`
8. **Final models:** `python train_dpo.py --name tuned --lr 5e-5` and `python train_dpo.py --name tuned_asg --lr 5e-5 --assignment`
9. **Scoring:** for each detector and dataset, e.g.
   `python score.py --detector tuned_asg --adapter /workspace/adapters/tuned_asg --assignment real --ids calibration,test --out scores/tuned_asg__calib_test.csv.gz`
   - Frozen-sampler ablation: the same command with `--frozen_sampler`
10. **DeBERTa:** `python deberta.py`
11. **Rewriter study:** `bash run_rewriters.sh`
12. **Evaluation:** `python eval.py`, then `python analysis.py <repo root>` for the summary's tables and figures

## Data (not included)

- DAIGT v2 (Kaggle `thedrcat/daigt-v2-train-dataset`) and PERSUADE 2.0 (Kaggle `nbroad/persaude-corpus-2`), downloaded in `experiment2.ipynb`
- Fast-DetectGPT's released ChatGPT/GPT-4 data ship with the authors' repository
- All generated text and score files were produced by the scripts above