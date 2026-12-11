"""Evaluate score files the way experiment2 does: cutoff = 1,981st smallest of the 2,000 calibration
scores, then caught at 1% (share of AI essays above it), AUROC and actual false alarms on the chosen split.

  python eval_dev.py --split dev  scores/lr*__calib_dev.csv.gz       # learning-rate sweep
  python eval_dev.py --split test scores/*__calib_test.csv.gz        # main table check
"""
import argparse, math
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

p = argparse.ArgumentParser()
p.add_argument("files", nargs="+")
p.add_argument("--split", default="dev")
p.add_argument("--col", default="fdg")
args = p.parse_args()

def cutoff(v, alpha=0.01):
    s = np.sort(v.dropna().values); return s[math.ceil((len(s) + 1) * (1 - alpha)) - 1]

rows = []
for f in args.files:
    s = pd.read_csv(f)
    cal, ev = s[s.split == "calibration"], s[s.split == args.split].dropna(subset=[args.col])
    cut = cutoff(cal[args.col])
    ai, hu = ev[ev.label == 1], ev[ev.label == 0]
    rows.append(dict(file=f.split("/")[-1], n_eval=len(ev), auroc=roc_auc_score(ev.label, ev[args.col]),
                     caught_at_1pct=(ai[args.col] > cut).mean(), false_alarms=(hu[args.col] > cut).mean()))
print(pd.DataFrame(rows).round(4).to_string(index=False))
