# Evaluate every detector score file in the repo.
# Inputs (relative to repo root):
#   results/scores_one.csv, results/scores_two.csv     baseline (calibration + test)
#   scores/{detector}__{dataset}.csv.gz                 new score files (calib_test / newmodel / rewrites / dev)
#   results/human_groups.csv, shared/assignments.csv
# Outputs: results/eval_summary.csv (long format) and results/eval_report.md (tables)
import glob, math, os, re
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

R = os.path.dirname(os.path.abspath(__file__))
SCORE_COLS = ["fdg", "likelihood", "logrank", "deberta"]
B = 1000
rng = np.random.default_rng(0)

def read(p):
    return pd.read_csv(p, low_memory=False)

# ---- collect files: {detector: {dataset: path}}
files = {}
legacy = {"base": "results/scores_one.csv", "base_2models": "results/scores_two.csv"}
for det, p in legacy.items():
    if os.path.exists(f"{R}/{p}"):
        files.setdefault(det, {})["calib_test"] = f"{R}/{p}"
for p in sorted(glob.glob(f"{R}/scores/*__*.csv*")):
    m = re.match(r"(.+)__(.+?)\.csv(\.gz)?$", os.path.basename(p))
    if m:
        ds = {"calib_dev_test": "calib_test"}.get(m.group(2), m.group(2))  # Lucas's tuned file name
        files.setdefault(m.group(1), {})[ds] = p

asg = read(f"{R}/shared/assignments.csv")[["prompt_name", "seen"]]
asg["seen"] = asg.seen.astype(str) == "True"
hg = read(f"{R}/results/human_groups.csv")[["essay_id", "ell_status"]]
hg["essay_id"] = hg.essay_id.astype(str)

def add_seen(d):
    d = d.drop(columns=[c for c in ["seen"] if c in d])
    return d.merge(asg, on="prompt_name", how="left")

def cutoff(calib_scores):
    v = np.sort(np.asarray(calib_scores, float))
    k = math.ceil((len(v) + 1) * 0.99)
    return v[min(k, len(v)) - 1]

def ci(vals):
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return lo, hi

def caught(ai, cut):
    ai = np.asarray(ai, float)
    return float((ai > cut).mean()) if len(ai) else np.nan

rows = []
def rec(det, col, dataset, subset, metric, value, lo=np.nan, hi=np.nan, n=np.nan):
    rows.append(dict(detector=det, score=col, dataset=dataset, subset=subset, metric=metric,
                     value=value, ci_lo=lo, ci_hi=hi, n=n))

cuts = {}
for det, ds in files.items():
    if "calib_test" not in ds:
        continue
    d = add_seen(read(ds["calib_test"]))
    d["essay_id"] = d.essay_id.astype(str)
    cal, te = d[d.split == "calibration"], d[d.split == "test"]
    te = te.merge(hg, on="essay_id", how="left")
    for col in [c for c in SCORE_COLS if c in d]:
        cut = cutoff(cal[col]); cuts[(det, col)] = cut
        h, a = te[te.label == 0][col].values, te[te.label == 1][col].values
        y = np.r_[np.zeros(len(h)), np.ones(len(a))]; s = np.r_[h, a]
        auc = roc_auc_score(y, s)
        bc, ba = [], []
        for _ in range(B):
            hi_ = rng.choice(h, len(h)); ai_ = rng.choice(a, len(a))
            bc.append(caught(ai_, cut))
            ba.append(roc_auc_score(y, np.r_[hi_, ai_]))
        rec(det, col, "test", "all", "auroc", auc, *ci(ba), n=len(s))
        rec(det, col, "test", "all", "caught", caught(a, cut), *ci(bc), n=len(a))
        rec(det, col, "test", "all", "false_alarm", float((h > cut).mean()), n=len(h))
        rec(det, col, "calibration", "all", "cutoff", cut, n=len(cal))
        for sv, g in te.groupby("seen"):
            name = "seen_asg" if sv else "unseen_asg"
            rec(det, col, "test", name, "caught", caught(g[g.label == 1][col], cut), n=int((g.label == 1).sum()))
            rec(det, col, "test", name, "false_alarm", caught(g[g.label == 0][col], cut), n=int((g.label == 0).sum()))
        for src, g in te[te.label == 1].groupby("source"):
            rec(det, col, "test", f"src:{src}", "caught", caught(g[col], cut), n=len(g))
        for st, g in te[te.label == 0].groupby("ell_status"):
            rec(det, col, "test", f"ell:{st}", "false_alarm", caught(g[col], cut), n=len(g))
            rec(det, col, "test", f"ell:{st}", "false_alarm_count", int((g[col] > cut).sum()), n=len(g))

for det, ds in files.items():
    for col in [c for c in SCORE_COLS if (det, c) in cuts]:
        cut = cuts[(det, col)]
        if "newmodel" in ds:
            d = add_seen(read(ds["newmodel"]))
            if col in d:
                rec(det, col, "newmodel", "all", "caught", caught(d[col], cut), n=len(d))
                for src, g in d.groupby("source"):
                    rec(det, col, "newmodel", f"src:{src}", "caught", caught(g[col], cut), n=len(g))
                for sv, g in d.groupby("seen"):
                    rec(det, col, "newmodel", "seen_asg" if sv else "unseen_asg", "caught", caught(g[col], cut), n=len(g))
        if "rewrites" in ds:
            d = read(ds["rewrites"])
            if col not in d:
                continue
            d["valid"] = d.valid.astype(str).isin(["True", "true", "1"]) if "valid" in d else True
            orig = d[d.attack == "original"].set_index("orig_essay_id")[col]
            rec(det, col, "rewrites", "original", "caught", caught(orig, cut), n=len(orig))
            for att in ["typo", "paraphrase"]:
                g = d[d.attack == att] if att == "typo" else d[(d.attack == att) & d.valid]  # typo fails spelling rule by design
                rec(det, col, "rewrites", att, "caught", caught(g[col], cut), n=len(g))
            ss = d[d.attack == "student_style"]
            g = ss[(ss.k == 0) & ss.valid]
            rec(det, col, "rewrites", "student_style", "caught", caught(g[col], cut), n=len(g))
            # best of 8: lowest-scoring valid rewrite per essay; if none valid, the attacker keeps the original
            best = ss[ss.valid].groupby("orig_essay_id")[col].min()
            best = best.reindex(orig.index).fillna(orig)
            rec(det, col, "rewrites", "best_of_8", "caught", caught(best, cut), n=len(best))
            for att, g in d[d.attack != "original"].groupby("attack"):
                rec(det, col, "rewrites", att, "valid_share", float(g.valid.mean()), n=len(g))

out = pd.DataFrame(rows)
out.to_csv(f"{R}/results/eval_summary.csv", index=False)

# ---- readable report
def pct(x): return "" if pd.isna(x) else f"{100 * x:.1f}%"
def get(det, col, dataset, subset, metric):
    m = out[(out.detector == det) & (out.score == col) & (out.dataset == dataset) & (out.subset == subset) & (out.metric == metric)]
    return m.iloc[0] if len(m) else None

lines = ["# Evaluation report (auto-generated by eval.py)", ""]
lines += ["## Test set (cutoff = 1% false alarms on 2,000 calibration student essays)", "",
          "| Detector | Score | AUROC [95% CI] | Caught at 1% [95% CI] | False alarms | Caught seen / unseen asg. | FA English learners | FA others |",
          "|---|---|---|---|---|---|---|---|"]
for (det, col) in cuts:
    au, ca, fa = get(det, col, "test", "all", "auroc"), get(det, col, "test", "all", "caught"), get(det, col, "test", "all", "false_alarm")
    s_, u_ = get(det, col, "test", "seen_asg", "caught"), get(det, col, "test", "unseen_asg", "caught")
    ey, en = get(det, col, "test", "ell:Yes", "false_alarm"), get(det, col, "test", "ell:No", "false_alarm")
    eyc, enc = get(det, col, "test", "ell:Yes", "false_alarm_count"), get(det, col, "test", "ell:No", "false_alarm_count")
    ell = lambda r, c: "" if r is None else f"{pct(r.value)} ({int(c.value)}/{int(r.n)})"
    lines.append(f"| {det} | {col} | {au.value:.3f} [{au.ci_lo:.3f}, {au.ci_hi:.3f}] | {pct(ca.value)} [{pct(ca.ci_lo)}, {pct(ca.ci_hi)}] | "
                 f"{pct(fa.value)} | {pct(s_.value) if s_ is not None else ''} / {pct(u_.value) if u_ is not None else ''} | "
                 f"{ell(ey, eyc)} | {ell(en, enc)} |")

src = out[(out.dataset == "test") & out.subset.str.startswith("src:") & (out.metric == "caught")]
if len(src):
    t = src.assign(det=src.detector + ":" + src.score, s=src.subset.str[4:]).pivot(index="s", columns="det", values="value")
    n = src.groupby(src.subset.str[4:]).n.first()
    lines += ["", "## Test set: caught at 1% by AI source", "", "| Source (n) | " + " | ".join(t.columns) + " |",
              "|---|" + "---|" * len(t.columns)]
    for s_, r in t.iterrows():
        lines.append(f"| {s_} ({int(n[s_])}) | " + " | ".join(pct(v) for v in r.values) + " |")

for dataset, subsets, title in [
        ("newmodel", ["all", "seen_asg", "unseen_asg"], "New model families (Gemma-2 / Phi-3.5): caught at 1%"),
        ("rewrites", ["original", "typo", "paraphrase", "student_style", "best_of_8"], "Rewrite attacks: caught at 1%")]:
    d = out[(out.dataset == dataset) & (out.metric == "caught")]
    if not len(d):
        continue
    extra = sorted(s for s in d.subset.unique() if s.startswith("src:"))
    cols = subsets + extra
    lines += ["", f"## {title}", "", "| Detector | Score | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
    for (det, col), g in d.groupby(["detector", "score"]):
        vals = g.set_index("subset").value
        lines.append(f"| {det} | {col} | " + " | ".join(pct(vals.get(c, np.nan)) for c in cols) + " |")
v = out[out.metric == "valid_share"].drop_duplicates(["subset"])
if len(v):
    lines += ["", "Valid rewrite share: " + ", ".join(f"{r.subset} {pct(r.value)} (n={int(r.n)})" for r in v.itertuples())]

open(f"{R}/results/eval_report.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
