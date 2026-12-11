"""Compute every number and figure in the final executive summary from the repo's score files."""
import json, math, os, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

R = sys.argv[1] if len(sys.argv) > 1 else "/home/claude/repo2/10423project-main"
OUT = "/home/claude/final/overleaf/figures"; os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(0)
J = {}

def rd(p): return pd.read_csv(os.path.join(R, p), low_memory=False)
asg = rd("shared/assignments.csv"); asg["seen"] = asg.seen.astype(str) == "True"
hg = rd("results/human_groups.csv")[["essay_id", "ell_status"]]

def cutoff(v):
    v = np.sort(np.asarray(v, float)); return v[math.ceil((len(v) + 1) * 0.99) - 1]

files = {"base": ("results/scores_one.csv", "fdg"), "base_asg": ("scores/base_asg__calib_test.csv.gz", "fdg"),
         "tuned": ("scores/tuned__calib_dev_test.csv.gz", "fdg"), "tuned_asg": ("scores/tuned_asg__calib_test.csv.gz", "fdg"),
         "tuned_asg_fs": ("scores/tuned_asg_fs__calib_test.csv.gz", "fdg"), "deberta": ("scores/deberta__calib_test.csv.gz", "deberta"),
         "base_2m": ("results/scores_two.csv", "fdg"), "base_lik": ("results/scores_one.csv", "likelihood"),
         "base_lr": ("results/scores_one.csv", "logrank"), "base_128": ("results/scores_two_128.csv", "fdg")}
cuts, main = {}, {}
for det, (f, col) in files.items():
    d = rd(f); d = d.drop(columns=[c for c in ["seen"] if c in d]).merge(asg[["prompt_name", "seen"]], on="prompt_name", how="left")
    cal, te = d[d.split == "calibration"], d[d.split == "test"].merge(hg, on="essay_id", how="left")
    c = cutoff(cal[col]); cuts[det] = c
    h, a = te[te.label == 0], te[te.label == 1]
    y = np.r_[np.zeros(len(h)), np.ones(len(a))]; s = np.r_[h[col], a[col]]
    bc = [(rng.choice(a[col].values, len(a)) > c).mean() for _ in range(1000)]
    m = dict(auroc=roc_auc_score(y, s), caught=(a[col] > c).mean(), ci=list(np.percentile(bc, [2.5, 97.5])),
             fa=(h[col] > c).mean(), fa_seen=(h[h.seen][col] > c).mean(), fa_unseen=(h[~h.seen][col] > c).mean(),
             n_h_seen=int(h.seen.sum()), n_h_unseen=int((~h.seen).sum()),
             caught_seen=(a[a.seen][col] > c).mean(), caught_unseen=(a[~a.seen][col] > c).mean(),
             ell_yes=int((h[h.ell_status == "Yes"][col] > c).sum()), n_ell_yes=int((h.ell_status == "Yes").sum()),
             ell_no=int((h[h.ell_status == "No"][col] > c).sum()), n_ell_no=int((h.ell_status == "No").sum()),
             n_test=len(te), n_ai=len(a), n_h=len(h))
    grp = a.source.map(lambda s: {"chat_gpt_moth": "ChatGPT", "radekgpt4": "GPT-4", "darragh_claude_v6": "Claude",
                                  "darragh_claude_v7": "Claude"}.get(s, "train_essays" if s == "train_essays" else "Other DAIGT"))
    m["by_src"] = {g: [float((a[grp == g][col] > c).mean()), int((grp == g).sum())] for g in ["ChatGPT", "GPT-4", "Claude", "Other DAIGT"]}
    main[det] = m
J["main"] = main

# new-model essays (Gemma/Phi)
nm = {}
for det, f in [("base", "scores/base__newmodel.csv.gz"), ("base_asg", "scores/base_asg__newmodel.csv.gz"),
               ("tuned", "scores/tuned__newmodel.csv.gz"), ("tuned_asg", "scores/tuned_asg__newmodel.csv.gz"),
               ("deberta", "scores/deberta__newmodel.csv.gz")]:
    d = rd(f); col = "deberta" if det == "deberta" else "fdg"
    d = d.drop(columns=[c for c in ["seen"] if c in d]).merge(asg[["prompt_name", "seen"]], on="prompt_name", how="left")
    nm[det] = dict(all=float((d[col] > cuts[det]).mean()), n=len(d),
                   seen=float((d[d.seen][col] > cuts[det]).mean()), unseen=float((d[~d.seen][col] > cuts[det]).mean()),
                   gemma=float((d[d.source.str.contains("gemma")][col] > cuts[det]).mean()),
                   phi=float((d[d.source.str.contains("phi")][col] > cuts[det]).mean()))
J["newmodel"] = nm

# attacks on 1,000 originals (Qwen2.5-7B rewrites)
att = {}
for det, f in [("base", "scores/base__rewrites.csv.gz"), ("base_asg", "scores/base_asg__rewrites.csv.gz"),
               ("tuned", "scores/tuned__rewrites.csv.gz"), ("tuned_asg", "scores/tuned_asg__rewrites.csv.gz"),
               ("deberta", "scores/deberta__rewrites.csv.gz")]:
    d = rd(f); col = "deberta" if det == "deberta" else "fdg"; c = cuts[det]
    d["valid"] = d.valid.astype(str).isin(["True", "true", "1"])
    o = d[d.attack == "original"].set_index("orig_essay_id")[col]
    ss = d[(d.attack == "student_style")]
    best = ss[ss.valid].groupby("orig_essay_id")[col].min().reindex(o.index).fillna(o)
    bs = [(rng.choice(best.values, len(best)) > c).mean() for _ in range(1000)]
    closed = d[(d.attack == "original") & d.orig_source.isin(["darragh_claude_v6", "darragh_claude_v7", "radekgpt4"])].orig_essay_id
    para = d[(d.attack == "paraphrase") & d.valid].set_index("orig_essay_id")[col]
    att[det] = dict(original=float((o > c).mean()), typo=float((d[d.attack == "typo"][col] > c).mean()),
                    paraphrase=float((para > c).mean()), student_any=float((ss[ss.valid][col] > c).mean()),
                    best8=float((best > c).mean()), best8_ci=list(np.percentile(bs, [2.5, 97.5])), n=len(o),
                    closed_orig=float((o.reindex(closed) > c).mean()), closed_para=float((para.reindex(closed).dropna() > c).mean()),
                    n_closed=len(closed))
J["attacks"] = att
r = rd("gen/rewrites.csv.gz"); r["valid"] = r.valid.astype(str).isin(["True", "true", "1"])
J["valid_share"] = r[r.attack != "original"].groupby("attack").valid.mean().to_dict()
J["near_copy"] = float((r[r.attack == "student_style"].sim >= 0.99).mean())

# rewriter experiment (summary written by rewriters_exp.py)
rw = rd("results/rewriters_summary.csv"); J["rwx"] = rw.to_dict(orient="records")
J["cuts"] = cuts
json.dump(J, open("/home/claude/final/numbers.json", "w"), indent=1, default=float)

# ------------------------- figures -------------------------
plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 8, "font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False})
C = {"base": "#2b6cb0", "tuned": "#dd6b20", "tuned_asg": "#2f855a", "deberta": "#b7791f"}
LBL = {"base": "Fast-DetectGPT (baseline)", "tuned": "DPO-tuned", "tuned_asg": "DPO-tuned + assignment", "deberta": "DeBERTa (supervised)"}
DETS = ["base", "tuned", "tuned_asg", "deberta"]

def bars(ax, groups, vals, ylabel=None, fs=6):
    w = 0.8 / len(DETS); x = np.arange(len(groups))
    for j, det in enumerate(DETS):
        ys = [100 * v for v in vals[det]]
        xs = x + (j - 1.5) * w
        ax.bar(xs, ys, w * 0.9, color=C[det], label=LBL[det])
        for xx, yy in zip(xs, ys): ax.text(xx, yy + 1.2, f"{yy:.0f}", ha="center", fontsize=fs - 1.3)
    ax.set_xticks(x); ax.set_xticklabels(groups); ax.set_ylim(0, 112)
    if ylabel: ax.set_ylabel(ylabel)

# Fig 2: (a) caught by writer, (b) false alarms seen/unseen/ELL
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.25), gridspec_kw={"width_ratios": [1.35, 1]})
groups = ["ChatGPT\n(n=727)", "GPT-4\n(n=60)", "Claude\n(n=598)", "11 other\nDAIGT", "Gemma/Phi\n(unseen)"]
vals = {det: [main[det]["by_src"]["ChatGPT"][0], main[det]["by_src"]["GPT-4"][0], main[det]["by_src"]["Claude"][0],
              main[det]["by_src"]["Other DAIGT"][0], nm[det]["all"]] for det in DETS}
bars(axs[0], groups, vals, "AI essays caught at 1% FA (%)")
axs[0].set_title("(a) Who gets caught: test AI essays by writing model")
ax = axs[1]; w = 0.2; x = np.arange(4)
for j, det in enumerate(DETS):
    m = main[det]
    ys = [100 * m["fa_seen"], 100 * m["fa_unseen"], 100 * m["ell_no"] / m["n_ell_no"], 100 * m["ell_yes"] / m["n_ell_yes"]]
    ax.bar(x + (j - 1.5) * w, ys, w * 0.9, color=C[det])
    for xx, yy in zip(x + (j - 1.5) * w, ys): ax.text(xx, yy + 0.06, f"{yy:.1f}", ha="center", fontsize=5.2)
ax.axhline(1.0, color="k", lw=0.7, ls="--"); ax.text(3.45, 1.07, "1% target", fontsize=5.5, ha="right")
ax.set_xticks(x); ax.set_xticklabels(["Seen\nassign.", "Unseen\nassign.", "Not Engl.\nlearners", "English\nlearners"], fontsize=6.5)
ax.set_ylabel("Students wrongly flagged (%)"); ax.set_title("(b) False alarms on test student essays")
fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.03), fontsize=6.5)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(f"{OUT}/fig_sources_fairness.pdf"); plt.close(fig)

# Fig 3: (a) attacks on 1,000 originals; (b) rewriter experiment best-of-4; (c) Claude+GPT-4 paraphrased
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.35), gridspec_kw={"width_ratios": [1, 1.25]})
ga = ["No\nrewrite", "Typos\n(3%)", "Para-\nphrase", "Student,\nany of 8", "Student,\nbest of 8"]
vals = {det: [att[det][k] for k in ["original", "typo", "paraphrase", "student_any", "best8"]] for det in DETS}
bars(axs[0], ga, vals, "AI essays caught at 1% FA (%)", fs=5.6)
axs[0].set_title("(a) Disguises by Qwen2.5-7B (1,000 AI essays)")
rws = ["original", "qwen25_7b", "llama31_8b", "gemma2_9b", "qwen25_14b", "phi35_mini"]
rl = {"original": "None", "qwen25_7b": "Qwen\n7B", "llama31_8b": "Llama\n8B*", "gemma2_9b": "Gemma\n9B",
      "qwen25_14b": "Qwen\n14B", "phi35_mini": "Phi-3.5\nmini"}
dn = {"base": "Fast-DetectGPT", "tuned": "DPO-tuned", "tuned_asg": "DPO-tuned + asg", "deberta": "DeBERTa"}
vals = {}
for det in DETS:
    vals[det] = []
    for rr in rws:
        q = rw[(rw.detector == dn[det]) & (rw.rewriter == rr) & (rw.group == "All") & (rw.attack == ("no_rewrite" if rr == "original" else "best_of_4"))]
        vals[det].append(float(q.caught.iloc[0]))
bars(axs[1], [rl[r] for r in rws], vals, None, fs=5.4)
axs[1].set_title("(b) Best of 4 student-style rewrites, by rewriter (299 essays)")
fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.03), fontsize=6.5)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(f"{OUT}/fig_attacks.pdf"); plt.close(fig)
print(json.dumps({k: J[k] for k in ["valid_share", "near_copy", "cuts"]}, indent=1, default=float))
for det in files:
    m = main[det]; print(f"{det:13s} AUROC {m['auroc']:.3f} caught {100*m['caught']:.1f} [{100*m['ci'][0]:.1f},{100*m['ci'][1]:.1f}] "
          f"FA {100*m['fa']:.2f} seen {100*m['fa_seen']:.2f} unseen {100*m['fa_unseen']:.2f} | caught seen {100*m['caught_seen']:.1f} unseen {100*m['caught_unseen']:.1f} "
          f"| ELL {m['ell_yes']}/{m['n_ell_yes']} others {m['ell_no']}/{m['n_ell_no']} | " + " ".join(f"{g}:{100*v[0]:.1f}" for g, v in m['by_src'].items()))
for det in nm: print("newmodel", det, {k: round(100 * v, 1) if isinstance(v, float) else v for k, v in nm[det].items()})
for det in att: print("attack", det, {k: (round(100 * v, 1) if isinstance(v, float) else v) for k, v in att[det].items()})
print("n_test", main["base"]["n_test"], "n_ai", main["base"]["n_ai"], "n_h", main["base"]["n_h"], "h seen/unseen", main["base"]["n_h_seen"], main["base"]["n_h_unseen"])
