#!/bin/bash
# Rewriter-variety experiment, end to end (~1.5 h on one RTX PRO 4500 if models are cached).
# Run from the repo root:   bash run_rewriters.sh 2>&1 | tee logs/rewriters.log
# Options (env vars):  REWRITERS="llama31_8b gemma2_9b phi35_mini qwen25_14b"   ADAPTERS=/workspace/adapters
set -u
cd "$(dirname "$0")"
export HF_HOME=${HF_HOME:-/workspace/hf_cache} TOKENIZERS_PARALLELISM=false
ADAPTERS=${ADAPTERS:-/workspace/adapters}
GEN_PY=${GEN_PY:-/workspace/venv-gen/bin/python}
DET_PY=${DET_PY:-/workspace/venv-det/bin/python}
REWRITERS=${REWRITERS:-"llama31_8b gemma2_9b phi35_mini qwen25_14b"}
mkdir -p logs scores results
T0=$(date +%s); say(){ echo "[$(( ($(date +%s)-T0)/60 )) min] $*"; }

# ---------- 0. preflight: stop early instead of failing an hour in ----------
say "preflight"
ok=1
for a in tuned tuned_asg; do
  [ -f "$ADAPTERS/$a/adapter_config.json" ] || { echo "  MISSING adapter: $ADAPTERS/$a  (set ADAPTERS=... or copy them here)"; ok=0; }
done
[ -f /workspace/fast-detect-gpt/scripts/fast_detect_gpt.py ] || { echo "  MISSING /workspace/fast-detect-gpt (authors' repo, used by score.py)"; ok=0; }
for f in gen/rewrites.csv.gz shared/daigt_splits.csv.gz score.py; do [ -f "$f" ] || { echo "  MISSING $f"; ok=0; }; done
$GEN_PY - <<'EOF' || ok=0
import importlib.util, sys
bad = [m for m in ("vllm", "sentence_transformers", "spellchecker") if importlib.util.find_spec(m) is None]
if bad: print("  MISSING in venv-gen:", bad); sys.exit(1)
EOF
$DET_PY - <<'EOF' || ok=0
import importlib.util, sys
bad = [m for m in ("peft", "transformers", "sklearn", "matplotlib", "sentencepiece", "google.protobuf") if importlib.util.find_spec(m) is None]
if bad: print("  MISSING in venv-det:", bad, "-> /workspace/venv-det/bin/pip install matplotlib sentencepiece protobuf"); sys.exit(1)
EOF
[ $ok = 1 ] || { say "preflight failed: fix the lines above and rerun"; exit 1; }
$GEN_PY - <<EOF
from huggingface_hub import model_info
import sys; sys.path.insert(0, ".")
M = {"llama31_8b": "meta-llama/Llama-3.1-8B-Instruct", "gemma2_9b": "google/gemma-2-9b-it",
     "mistral_7b": "mistralai/Mistral-7B-Instruct-v0.3"}
for r in "$REWRITERS".split():
    if r in M:
        try: model_info(M[r]); print("  access ok:", M[r])
        except Exception as e: print("  WARNING no access to", M[r], "- that rewriter will fail (huggingface-cli login?)")
EOF

# ---------- 1. pick the 300 originals; reuse Qwen2.5-7B rewrites ----------
say "select originals"
$GEN_PY rewriters_exp.py --phase select || exit 1

# ---------- 2. generate with each rewriter (one process each, so vLLM frees the GPU) ----------
for r in $REWRITERS; do
  if [ -f "gen/rwx_$r.csv.gz" ]; then say "skip $r (already generated)"; continue; fi
  say "generate: $r"
  $GEN_PY rewriters_exp.py --phase gen --rewriter "$r" > "logs/rwx_gen_$r.log" 2>&1 \
    && say "  done: $(tail -1 logs/rwx_gen_$r.log)" || say "  FAILED $r (see logs/rwx_gen_$r.log) - continuing without it"
done

# ---------- 3. validity (meaning, length, spelling) ----------
say "validity"
$GEN_PY rewriters_exp.py --phase validity || exit 1

# ---------- 4. score with the three GPT-Neo detectors ----------
for det in base tuned tuned_asg; do
  case $det in
    base)      A="";                                          ;;
    tuned)     A="--adapter $ADAPTERS/tuned";                 ;;
    tuned_asg) A="--adapter $ADAPTERS/tuned_asg --assignment real" ;;
  esac
  say "check stored calibration: $det"
  $DET_PY score.py --detector $det $A --ids calibration --limit 40 --out scores/rwx_check_$det.csv.gz > logs/rwx_check_$det.log 2>&1
  if ! $DET_PY rewriters_exp.py --phase check --detector $det; then
    say "  rescoring 2,000 calibration essays for $det (~2 min)"
    $DET_PY score.py --detector $det $A --ids calibration --out scores/${det}__calib_rwx.csv.gz > logs/rwx_calib_$det.log 2>&1
  fi
  say "score rewrites: $det"
  $DET_PY score.py --detector $det $A --input gen/rewriters_exp.csv.gz --out scores/${det}__rwx.csv.gz \
    > logs/rwx_score_$det.log 2>&1 && say "  $(tail -1 logs/rwx_score_$det.log)" || say "  FAILED (logs/rwx_score_$det.log)"
done

# ---------- 5. DeBERTa (reuses /workspace/deberta_model if present, else trains it in ~5 min) ----------
say "DeBERTa"
$DET_PY rewriters_exp.py --phase deberta > logs/rwx_deberta.log 2>&1 && say "  $(tail -1 logs/rwx_deberta.log)" || say "  FAILED (logs/rwx_deberta.log)"

# ---------- 6. tables and chart ----------
say "evaluate"
$DET_PY rewriters_exp.py --phase eval
say "ALL DONE -> results/rewriters_report.md, results/fig_rewriters.png"
