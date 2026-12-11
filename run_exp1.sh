export HF_HOME=/workspace/hf_cache
cd /workspace/fast-detect-gpt
mkdir -p exp_gpt3to4/results
for D in xsum writing pubmed; do
  for M in gpt-3.5-turbo gpt-4; do
    echo "=== $D $M ==="
    python scripts/fast_detect_gpt.py \
      --sampling_model_name gpt-j-6B --scoring_model_name gpt-neo-2.7B \
      --discrepancy_analytic --cache_dir /workspace/hf_cache \
      --dataset $D --dataset_file exp_gpt3to4/data/${D}_${M} \
      --output_file exp_gpt3to4/results/${D}_${M}.gpt-j-6B_gpt-neo-2.7B
  done
done
echo "ALL DONE"
