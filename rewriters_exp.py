"""Rewriter-variety experiment: do different rewriting models evade the detectors differently?

300 test AI essays (all Claude/GPT-4/ChatGPT originals from gen/rewrites.csv.gz, 67 from the other DAIGT
sources, 50 Gemma, 50 Phi) are rewritten by several open models with the SAME prompts and validity rules
as gen_rewrites.py: 1 paraphrase + 4 student-style rewrites each. Qwen2.5-7B is reused from the existing
rewrites (k < 4), so it is not regenerated. Run from the repo root, one phase at a time (run_rewriters.sh
does it all):

  python rewriters_exp.py --phase select                      # -> gen/rwx_base.csv.gz (originals + Qwen-7B rows)
  python rewriters_exp.py --phase gen --rewriter llama31_8b    # -> gen/rwx_llama31_8b.csv.gz   (vLLM)
  python rewriters_exp.py --phase validity                     # -> gen/rewriters_exp.csv.gz    (all rows, valid flag)
  python rewriters_exp.py --phase check --detector tuned       # exit 0 if stored calibration scores reproduce
  python rewriters_exp.py --phase deberta                      # -> scores/deberta__rwx.csv.gz + calibration
  python rewriters_exp.py --phase eval                         # -> results/rewriters_report.md, _summary.csv, fig
Add --dry_run to gen/validity to test the plumbing without a GPU.
"""
import argparse, json, os, re, sys, time
import numpy as np, pandas as pd

REWRITERS = {
    "llama31_8b":  dict(model="meta-llama/Llama-3.1-8B-Instruct", llm={"dtype": "bfloat16"}),
    "gemma2_9b":   dict(model="google/gemma-2-9b-it", llm={"dtype": "bfloat16"}),
    "phi35_mini":  dict(model="microsoft/Phi-3.5-mini-instruct", llm={"dtype": "bfloat16"}),
    "qwen25_14b":  dict(model="Qwen/Qwen2.5-14B-Instruct-AWQ", llm={"quantization": "awq", "dtype": "float16"}),
    "mistral_7b":  dict(model="mistralai/Mistral-7B-Instruct-v0.3", llm={"dtype": "bfloat16"}),
}
LABEL = {"original": "No rewrite", "qwen25_7b": "Qwen2.5-7B", "llama31_8b": "Llama-3.1-8B (same as polisher)",
         "gemma2_9b": "Gemma-2-9B", "phi35_mini": "Phi-3.5-mini", "qwen25_14b": "Qwen2.5-14B",
         "mistral_7b": "Mistral-7B-v0.3"}
CLOSED = {"darragh_claude_v6": "Claude", "darragh_claude_v7": "Claude", "radekgpt4": "GPT-4",
          "chat_gpt_moth": "ChatGPT"}
NEW = {"gemma-2-9b-it": "Gemma/Phi", "phi-3.5-mini-instruct": "Gemma/Phi"}
N_STYLE = 4

PARA = "Paraphrase the following essay. Keep every argument and roughly the same length. Return only the essay.\n\n{essay}"
STYLE = "Rewrite this essay as a grade-{grade} student would write it; keep every argument. Return only the essay.\n\n{essay}"
PRE = re.compile(r"^\s*(?:sure|certainly|of course|absolutely|okay|here(?:'s| is| are)|below is|i have|i've|the following)\b[^\n]*(?:\n|$)", re.I)
TITLE = re.compile(r"^\s*(?:#+[^\n]*|\*\*[^*\n]{1,100}\*\*|title:[^\n]*)\s*\n", re.I)
TAIL = re.compile(r"\n\s*(?:-{3,}|\(?word count|\*{0,2}(?:note|changes|i made|key changes)\b|i hope this|let me know)[\s\S]*$", re.I)


def clean(x):  # identical to gen_rewrites.py
    x = PRE.sub("", str(x).strip(), count=1).strip()
    x = TITLE.sub("", x + "\n", count=1).strip()
    return TAIL.sub("", x).strip().replace("**", "").strip()


def group_of(src):
    return CLOSED.get(src) or NEW.get(src) or "Other DAIGT"


p = argparse.ArgumentParser()
p.add_argument("--phase", required=True, choices=["select", "gen", "validity", "check", "deberta", "eval"])
p.add_argument("--rewriter", default="")
p.add_argument("--detector", default="")
p.add_argument("--n_other", type=int, default=67)
p.add_argument("--n_new", type=int, default=50)            # per new-model family (Gemma, Phi)
p.add_argument("--dry_run", action="store_true")
args = p.parse_args()
os.makedirs("gen", exist_ok=True); os.makedirs("scores", exist_ok=True); os.makedirs("results", exist_ok=True)
BASE, ALL = "gen/rwx_base.csv.gz", "gen/rewriters_exp.csv.gz"

# ======================= select =======================
if args.phase == "select":
    r = pd.read_csv("gen/rewrites.csv.gz")
    o = r[r.attack == "original"]
    closed = o[o.orig_source.isin(CLOSED)]
    other = o[~o.orig_source.isin(CLOSED) & ~o.orig_source.isin(NEW)]
    other = other.groupby("orig_source", group_keys=False).apply(lambda g: g.sample(n=min(len(g), 6), random_state=0))
    other = other.sample(n=min(args.n_other, len(other)), random_state=0)
    new = pd.concat([o[o.orig_source == s].sample(n=args.n_new, random_state=0) for s in NEW])
    keep = pd.concat([closed, other, new])
    ids = set(keep.orig_essay_id.astype(str))
    r["orig_essay_id"] = r.orig_essay_id.astype(str)
    sub = r[r.orig_essay_id.isin(ids)]
    qwen = sub[(sub.attack == "paraphrase") | ((sub.attack == "student_style") & (sub.k < N_STYLE))].copy()
    qwen["rewriter"] = "qwen25_7b"
    orig = sub[sub.attack == "original"].copy(); orig["rewriter"] = "original"
    # grade used for each original in the Qwen run, reused by every rewriter
    grade = sub[sub.attack == "student_style"].groupby("orig_essay_id").grade.first()
    orig["grade"] = orig.orig_essay_id.map(grade)
    out = pd.concat([orig, qwen], ignore_index=True)
    out["group"] = out.orig_source.map(group_of)
    out.to_csv(BASE, index=False)
    print(f"{len(orig)} originals:", orig.orig_source.map(group_of).value_counts().to_dict(),
          f"| reused Qwen2.5-7B rows: {len(qwen)}", flush=True)

# ======================= gen =======================
elif args.phase == "gen":
    name = args.rewriter; cfg = REWRITERS[name]
    orig = pd.read_csv(BASE)
    orig = orig[orig.attack == "original"].reset_index(drop=True)
    t0 = time.time()
    if args.dry_run:
        para = [t[::-1][:50] + " " + t for t in orig.text]
        style = [["Sure, here it is:\n\n" + t] * N_STYLE for t in orig.text]
    else:
        from vllm import LLM, SamplingParams
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(cfg["model"])
        llm = LLM(cfg["model"], max_model_len=4096, seed=0, gpu_memory_utilization=0.9, **cfg["llm"])
        chat = lambda m: tok.apply_chat_template([{"role": "user", "content": m}], tokenize=False,
                                                 add_generation_prompt=True)
        mx = [min(int(1.5 * len(tok(t).input_ids)) + 32, 2000) for t in orig.text]
        res = llm.generate([chat(PARA.format(essay=t)) for t in orig.text],
                           [SamplingParams(temperature=0.7, top_p=0.9, max_tokens=m, seed=i) for i, m in enumerate(mx)])
        para = [x.outputs[0].text for x in res]
        res = llm.generate([chat(STYLE.format(grade=int(g), essay=t)) for t, g in zip(orig.text, orig.grade)],
                           [SamplingParams(n=N_STYLE, temperature=1.0, top_p=1.0, max_tokens=m, seed=i)
                            for i, m in enumerate(mx)])
        style = [[o.text for o in x.outputs] for x in res]
    mins = round((time.time() - t0) / 60, 1)
    rows = []
    for r, pt, st in zip(orig.itertuples(), para, style):
        base = dict(orig_essay_id=r.orig_essay_id, orig_source=r.orig_source, prompt_name=r.prompt_name,
                    seen=r.seen, group=r.group, rewriter=name)
        rows.append({**base, "attack": "paraphrase", "k": 0, "grade": None, "text": clean(pt)})
        for k, s in enumerate(st):
            rows.append({**base, "attack": "student_style", "k": k, "grade": int(r.grade), "text": clean(s)})
    out = pd.DataFrame(rows)
    out.insert(0, "rewrite_id", [f"rx_{name}_{i:05d}" for i in range(len(out))])
    out.to_csv(f"gen/rwx_{name}.csv.gz", index=False)
    json.dump(dict(rewriter=name, model=cfg["model"], rows=len(out), gen_minutes=mins),
              open(f"gen/rwx_{name}_stats.json", "w"), indent=1)
    print(f"{name}: {len(out)} rewrites in {mins} min", flush=True)

# ======================= validity =======================
elif args.phase == "validity":
    base = pd.read_csv(BASE)
    news = [f"gen/rwx_{n}.csv.gz" for n in REWRITERS if os.path.exists(f"gen/rwx_{n}.csv.gz")]
    print("rewriter files:", news, flush=True)
    new = pd.concat([pd.read_csv(f) for f in news], ignore_index=True) if news else pd.DataFrame()
    if len(new):
        med = json.load(open("gen/rewrite_stats.json"))["student_misspell_median"]
        if args.dry_run:
            vocab = None
        else:
            from spellchecker import SpellChecker
            vocab = set(SpellChecker().word_frequency.dictionary.keys())
        words = lambda t: re.findall(r"\b[a-z]{2,}\b", str(t))
        def misspell(t):
            w = words(t)
            if not w: return float("nan")
            return 0.0 if vocab is None else sum(x not in vocab for x in w) / len(w)
        orig_text = base[base.attack == "original"].set_index(base[base.attack == "original"].orig_essay_id.astype(str)).text
        src = new.orig_essay_id.astype(str).map(orig_text)
        n = lambda s: s.fillna("").astype(str).str.split().str.len()
        new["len_ratio"] = n(new.text) / n(src)
        new["misspell_rate"] = new.text.map(misspell)
        if args.dry_run:
            new["sim"] = 0.9
        else:
            from sentence_transformers import SentenceTransformer
            m = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device="cuda")
            e1 = m.encode(new.text.fillna("").astype(str).tolist(), batch_size=64, normalize_embeddings=True)
            e0 = m.encode(src.fillna("").astype(str).tolist(), batch_size=64, normalize_embeddings=True)
            new["sim"] = (e1 * e0).sum(1)
        new["valid"] = (new.sim >= 0.85) & new.len_ratio.between(0.7, 1.3) & (new.misspell_rate <= 2 * med)
    allr = pd.concat([base, new], ignore_index=True)
    allr["valid"] = allr.valid.astype(str).isin(["True", "true", "1", "1.0"])
    allr.loc[allr.attack == "original", "valid"] = True
    allr.to_csv(ALL, index=False)
    s = allr[allr.attack != "original"].groupby(["rewriter", "attack"]).agg(
        rows=("valid", "size"), valid=("valid", "mean"), sim=("sim", "median"), len_ratio=("len_ratio", "median"))
    print(s.round(3).to_string(), f"\nwrote {ALL}: {len(allr)} rows", flush=True)

# ======================= check stored calibration =======================
elif args.phase == "check":
    stored = {"base": ("results/scores_one.csv", "essay_id"), "tuned": ("scores/tuned__calib_dev_test.csv.gz", "essay_id"),
              "tuned_asg": ("scores/tuned_asg__calib_test.csv.gz", "essay_id")}[args.detector]
    a = pd.read_csv(f"scores/rwx_check_{args.detector}.csv.gz")[["essay_id", "fdg"]]
    b = pd.read_csv(stored[0])[["essay_id", "fdg"]]
    m = a.merge(b, on="essay_id", suffixes=("_new", "_stored"))
    diff = float((m.fdg_new - m.fdg_stored).abs().max()) if len(m) else float("inf")
    ok = len(m) >= 20 and diff < 0.02
    print(f"[{args.detector}] {len(m)} calibration essays compared, max |diff| = {diff:.4f} -> "
          f"{'MATCH: reuse stored cutoff' if ok else 'MISMATCH: will rescore calibration'}", flush=True)
    sys.exit(0 if ok else 1)

# ======================= deberta =======================
elif args.phase == "deberta":
    import torch
    from datasets import Dataset
    from transformers import (AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer,
                              DataCollatorWithPadding)
    M, MD = "microsoft/deberta-v3-base", os.environ.get("DEBERTA_DIR", "/workspace/deberta_model")
    s = pd.read_csv("shared/daigt_splits.csv.gz")
    asg = pd.read_csv("shared/assignments.csv"); seen = set(asg.prompt_name[asg.seen.astype(str) == "True"])
    trained = os.path.exists(os.path.join(MD, "config.json"))
    tok = AutoTokenizer.from_pretrained(MD if trained else M)
    def ds(d):
        return Dataset.from_dict({"text": d.text.astype(str).tolist()}).map(
            lambda b: tok(b["text"], truncation=True, max_length=512), batched=True, remove_columns=["text"])
    targs = TrainingArguments("/workspace/deberta_tmp", per_device_train_batch_size=16, per_device_eval_batch_size=64,
                              learning_rate=2e-5, num_train_epochs=1, warmup_ratio=0.1, weight_decay=0.01, bf16=True,
                              logging_steps=100, save_strategy="no", report_to=[], seed=0)
    if trained:
        print("using existing DeBERTa model", MD, flush=True)
        t = Trainer(model=AutoModelForSequenceClassification.from_pretrained(MD), args=targs,
                    data_collator=DataCollatorWithPadding(tok))
    else:
        print("no DeBERTa model at", MD, "-> training (same settings as deberta.py, ~5 min)", flush=True)
        tr = s[(s.split == "train") & s.prompt_name.isin(seen)]
        dtr = Dataset.from_dict({"text": tr.text.astype(str).tolist(), "label": tr.label.astype(int).tolist()}).map(
            lambda b: tok(b["text"], truncation=True, max_length=512), batched=True, remove_columns=["text"])
        t = Trainer(model=AutoModelForSequenceClassification.from_pretrained(M, num_labels=2), args=targs,
                    train_dataset=dtr, data_collator=DataCollatorWithPadding(tok))
        t.train(); t.save_model(MD); tok.save_pretrained(MD)
    def score(d):
        pr = t.predict(ds(d)).predictions
        return pr[:, 1] - pr[:, 0]
    cal = s[s.split == "calibration"]
    cal[["essay_id", "split", "label"]].assign(deberta=score(cal)).to_csv("scores/deberta__calib_rwx.csv.gz", index=False)
    allr = pd.read_csv(ALL)
    allr.drop(columns=["text"]).assign(deberta=score(allr)).to_csv("scores/deberta__rwx.csv.gz", index=False)
    print("DeBERTa scored", len(cal), "calibration essays and", len(allr), "texts", flush=True)

# ======================= eval =======================
else:
    allr = pd.read_csv(ALL).drop(columns=["text"])
    allr["orig_essay_id"] = allr.orig_essay_id.astype(str)
    allr["valid"] = allr.valid.astype(str).isin(["True", "true", "1", "1.0"])
    DET = [("base", "fdg", "Fast-DetectGPT"), ("tuned", "fdg", "DPO-tuned"), ("tuned_asg", "fdg", "DPO-tuned + asg"),
           ("deberta", "deberta", "DeBERTa")]
    stored = {"base": "results/scores_one.csv", "tuned": "scores/tuned__calib_dev_test.csv.gz",
              "tuned_asg": "scores/tuned_asg__calib_test.csv.gz"}
    cut, used, sc = {}, {}, {}
    for det, col, _ in DET:
        f = f"scores/{det}__rwx.csv.gz"
        if not os.path.exists(f):
            print("missing", f, "- skipped", flush=True); continue
        calf = f"scores/{det}__calib_rwx.csv.gz"
        calf = calf if os.path.exists(calf) else stored.get(det)
        c = pd.read_csv(calf); c = c[c.split == "calibration"][col].dropna().sort_values().values
        cut[det] = c[min(int(np.ceil((len(c) + 1) * 0.99)), len(c)) - 1]; used[det] = calf
        x = pd.read_csv(f)[["rewrite_id", col]].rename(columns={col: "score"})
        sc[det] = allr.merge(x, on="rewrite_id", how="inner")
    rng = np.random.default_rng(0)
    rows = []
    for det, col, dname in DET:
        if det not in sc: continue
        d, c = sc[det], cut[det]
        orig = d[d.attack == "original"].set_index("orig_essay_id").score
        for rw in ["original"] + [r for r in LABEL if r != "original" and r in set(d.rewriter)]:
            for grp in ["All", "Claude", "GPT-4", "ChatGPT", "Other DAIGT", "Gemma/Phi"]:
                ids = orig.index if grp == "All" else d[(d.attack == "original") & (d.group == grp)].orig_essay_id
                o = orig.reindex(ids)
                if rw == "original":
                    res = {"no_rewrite": o}
                else:
                    g = d[(d.rewriter == rw) & d.orig_essay_id.isin(ids)]
                    para = g[(g.attack == "paraphrase") & g.valid].set_index("orig_essay_id").score
                    st = g[(g.attack == "student_style") & g.valid]
                    best = st.groupby("orig_essay_id").score.min().reindex(o.index)
                    best = best.fillna(o)                  # no valid rewrite: the attacker keeps the original
                    res = {"paraphrase": para, "student_any": st.score, "best_of_4": best}
                for att, v in res.items():
                    v = v.dropna().values
                    val = float((v > c).mean()) if len(v) else np.nan
                    lo = hi = np.nan
                    if att in ("best_of_4", "no_rewrite") and grp == "All" and len(v):
                        bs = [(rng.choice(v, len(v)) > c).mean() for _ in range(1000)]
                        lo, hi = np.percentile(bs, [2.5, 97.5])
                    rows.append(dict(detector=dname, rewriter=rw, group=grp, attack=att, caught=val, n=len(v),
                                     ci_lo=lo, ci_hi=hi))
    out = pd.DataFrame(rows)
    out.to_csv("results/rewriters_summary.csv", index=False)
    v = allr[allr.attack != "original"].groupby(["rewriter", "attack"]).agg(
        n=("valid", "size"), valid=("valid", "mean"), sim=("sim", "median")).reset_index()

    pct = lambda x: "" if pd.isna(x) else f"{100 * x:.0f}%"
    dets = [dn for det, _, dn in DET if det in sc]
    rws = [r for r in LABEL if r in set(out.rewriter)]
    n_orig = int((allr.attack == "original").sum())
    L = ["# Rewriter experiment (auto-generated by rewriters_exp.py)", "",
         f"{n_orig} test AI essays; each rewriter makes 1 paraphrase + {N_STYLE} student-style rewrites with the same "
         "prompts and validity rules as the main attacks. Caught = share above each detector's 1% false-alarm cutoff "
         "(cutoff files: " + ", ".join(f"{k}: {os.path.basename(v)}" for k, v in used.items()) + ").", "",
         f"## Best of 4 student-style rewrites (lowest-scoring valid rewrite per essay), all {n_orig} essays", "",
         "| Rewriter | " + " | ".join(dets) + " |", "|---|" + "---|" * len(dets)]
    for rw in rws:
        att = "no_rewrite" if rw == "original" else "best_of_4"
        cells = []
        for dn in dets:
            r = out[(out.detector == dn) & (out.rewriter == rw) & (out.group == "All") & (out.attack == att)]
            cells.append("" if not len(r) else f"{pct(r.caught.iloc[0])} [{pct(r.ci_lo.iloc[0])}–{pct(r.ci_hi.iloc[0])}]")
        L.append(f"| {LABEL[rw]} | " + " | ".join(cells) + " |")
    for att, title in [("paraphrase", "Paraphrase (valid only)"), ("student_any", "Student style, any of 4 (valid only)")]:
        L += ["", f"## {title}, all essays", "", "| Rewriter | " + " | ".join(dets) + " |", "|---|" + "---|" * len(dets)]
        for rw in [r for r in rws if r != "original"]:
            L.append(f"| {LABEL[rw]} | " + " | ".join(pct(out[(out.detector == dn) & (out.rewriter == rw) & (out.group == "All")
                     & (out.attack == att)].caught.mean()) for dn in dets) + " |")
    for grp in ["Claude", "GPT-4", "ChatGPT", "Other DAIGT", "Gemma/Phi"]:
        n0 = int(out[(out.group == grp) & (out.attack == "no_rewrite")].n.max())
        L += ["", f"## {grp} originals (n={n0}): no rewrite / paraphrase / best of 4", "",
              "| Rewriter | " + " | ".join(dets) + " |", "|---|" + "---|" * len(dets)]
        for rw in rws:
            cells = []
            for dn in dets:
                q = out[(out.detector == dn) & (out.rewriter == rw) & (out.group == grp)].set_index("attack").caught
                cells.append(pct(q.get("no_rewrite")) if rw == "original" else f"{pct(q.get('paraphrase'))} / {pct(q.get('best_of_4'))}")
            L.append(f"| {LABEL[rw]} | " + " | ".join(cells) + " |")
    L += ["", "## Valid share and median meaning similarity", "", "| Rewriter | Attack | Rewrites | Valid | Median sim |",
          "|---|---|---|---|---|"]
    for r in v.itertuples():
        L.append(f"| {LABEL.get(r.rewriter, r.rewriter)} | {r.attack} | {r.n} | {pct(r.valid)} | {r.sim:.3f} |")
    open("results/rewriters_report.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L), flush=True)

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    colors = {"Fast-DetectGPT": "#2b7de0", "DPO-tuned": "#f07232", "DPO-tuned + asg": "#00b894", "DeBERTa": "#f0a500"}
    fig, ax = plt.subplots(figsize=(12, 4.8), dpi=200)
    w = 0.8 / len(dets)
    for j, dn in enumerate(dets):
        ys = []
        for rw in rws:
            att = "no_rewrite" if rw == "original" else "best_of_4"
            r = out[(out.detector == dn) & (out.rewriter == rw) & (out.group == "All") & (out.attack == att)]
            ys.append(100 * r.caught.iloc[0] if len(r) else np.nan)
        xs = np.arange(len(rws)) + (j - (len(dets) - 1) / 2) * w
        ax.bar(xs, ys, w * 0.92, label=dn, color=colors.get(dn))
        for xx, yy in zip(xs, ys):
            if not np.isnan(yy): ax.text(xx, yy + 1, f"{yy:.0f}", ha="center", fontsize=7)
    ax.set_xticks(range(len(rws))); ax.set_xticklabels([LABEL[r].replace(" (", "\n(") for r in rws], fontsize=9)
    ax.set_ylabel("Caught at 1% false alarms (%)"); ax.set_ylim(0, 110)
    ax.set_title("AI essays still caught after best-of-4 student-style rewriting, by rewriting model")
    ax.legend(ncol=len(dets), fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig("results/fig_rewriters.png")
    print("wrote results/rewriters_report.md, results/rewriters_summary.csv, results/fig_rewriters.png", flush=True)
