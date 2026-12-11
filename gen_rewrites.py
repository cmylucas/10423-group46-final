"""Task 3: rewrite attacks on 1,000 AI essays, plus validity measures.

Needs gen/newmodel_test.csv.gz (Task 2) to exist. Two phases, run one after the other:
  python gen_rewrites.py --phase generate     # Qwen2.5-7B rewrites (vLLM)   -> gen/rewrites_raw.csv.gz
  python gen_rewrites.py --phase score        # similarity, length, spelling -> gen/rewrites.csv.gz + gen/rewrite_stats.json
Quick test: add  --n_daigt 10 --n_new 10 --suffix _test  to both commands.
If short on time: --n_style 4  (then --n_daigt 250 --n_new 250).
"""
import argparse, json, re, time
import numpy as np, pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--phase", choices=["generate", "score"], required=True)
p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
p.add_argument("--n_daigt", type=int, default=500)
p.add_argument("--n_new", type=int, default=500)       # half Gemma, half Phi
p.add_argument("--n_style", type=int, default=8)       # student_style samples per essay
p.add_argument("--cap", type=int, default=150)         # max originals from one DAIGT source
p.add_argument("--suffix", default="")
p.add_argument("--dry_run", action="store_true")
args = p.parse_args()
RAW, OUT = f"gen/rewrites_raw{args.suffix}.csv.gz", f"gen/rewrites{args.suffix}.csv.gz"
STATS = f"gen/rewrite_stats{args.suffix}.json"

PARA = "Paraphrase the following essay. Keep every argument and roughly the same length. Return only the essay.\n\n{essay}"
STYLE = "Rewrite this essay as a grade-{grade} student would write it; keep every argument. Return only the essay.\n\n{essay}"

def typo(text, rng, rate=0.03):
    """Corrupt 3% of eligible words (letters only, length >= 3) with a swap, drop or duplicate."""
    parts = re.split(r"(\s+)", text)
    idx = [i for i, w in enumerate(parts) if re.fullmatch(r"[A-Za-z]{3,}[^\sA-Za-z]*", w)]
    for i in rng.choice(idx, size=max(1, round(rate * len(idx))), replace=False) if idx else []:
        w = parts[i]; core = re.match(r"[A-Za-z]+", w).group(); rest = w[len(core):]
        j = int(rng.integers(0, len(core) - 1)); op = rng.integers(0, 3)
        if op == 0:   core = core[:j] + core[j + 1] + core[j] + core[j + 2:]      # swap
        elif op == 1: core = core[:j] + core[j + 1:]                              # drop
        else:         core = core[:j] + core[j] + core[j:]                        # duplicate
        parts[i] = core + rest
    return "".join(parts)

PRE = re.compile(r"^\s*(?:sure|certainly|of course|absolutely|okay|here(?:'s| is| are)|below is|i have|i've|the following)\b[^\n]*(?:\n|$)", re.I)
TITLE = re.compile(r"^\s*(?:#+[^\n]*|\*\*[^*\n]{1,100}\*\*|title:[^\n]*)\s*\n", re.I)
TAIL = re.compile(r"\n\s*(?:-{3,}|\(?word count|\*{0,2}(?:note|changes|i made|key changes)\b|i hope this|let me know)[\s\S]*$", re.I)

def clean(x):
    x = PRE.sub("", x.strip(), count=1).strip()
    x = TITLE.sub("", x + "\n", count=1).strip()
    return TAIL.sub("", x).strip().replace("**", "").strip()

# ================= phase 1: generate =================
if args.phase == "generate":
    d = pd.read_csv("shared/daigt_splits.csv.gz")
    a = pd.read_csv("shared/assignments.csv")[["prompt_name", "seen"]]
    d = d.merge(a, on="prompt_name")
    ai = d[(d.split == "test") & (d.label == 1) & (d.source != "train_essays")]   # 1 stray Kaggle row
    # spread the DAIGT originals evenly over sources: equal share per source, capped by source size and --cap
    sizes = ai.source.value_counts()
    q = 0
    while sizes.clip(upper=min(q + 1, args.cap)).sum() <= args.n_daigt and q < args.cap:
        q += 1
    take = sizes.clip(upper=q)
    extra = args.n_daigt - take.sum()                          # hand out the remainder, biggest sources first
    for s in sizes.index:
        if extra <= 0: break
        if take[s] < min(sizes[s], args.cap): take[s] += 1; extra -= 1
    daigt = pd.concat([ai[ai.source == s].sample(n=int(n), random_state=0) for s, n in take.items() if n > 0])
    print("DAIGT originals per source:", take[take > 0].to_dict(), flush=True)

    new = pd.read_csv("gen/newmodel_test.csv.gz")
    new = pd.concat([new[new.source == s].sample(n=args.n_new // 2, random_state=0) for s in new.source.unique()])
    cols = ["essay_id", "source", "prompt_name", "seen", "text"]
    orig = pd.concat([daigt[cols], new[cols]], ignore_index=True)
    orig["essay_id"] = orig.essay_id.astype(str)
    rng = np.random.default_rng(0)
    orig["grade"] = rng.integers(6, 13, size=len(orig))
    print(f"{len(orig)} originals", flush=True)

    rows = []
    def add(r, attack, k, text, grade=None):
        rows.append(dict(orig_essay_id=r.essay_id, orig_source=r.source, prompt_name=r.prompt_name, seen=r.seen,
                         attack=attack, k=k, grade=grade, text=text, raw_output=text))
    for r in orig.itertuples():
        add(r, "original", 0, r.text)
        add(r, "typo", 0, typo(r.text, rng))

    t0 = time.time()
    if args.dry_run:
        para = [r.text for r in orig.itertuples()]
        style = [["Sure, here it is:\n\n" + r.text] * args.n_style for r in orig.itertuples()]
    else:
        from vllm import LLM, SamplingParams
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model)
        llm = LLM(args.model, dtype="bfloat16", max_model_len=4096, seed=0, gpu_memory_utilization=0.9)
        chat = lambda m: tok.apply_chat_template([{"role": "user", "content": m}], tokenize=False, add_generation_prompt=True)
        mx = [min(int(1.5 * len(tok(t).input_ids)) + 32, 2000) for t in orig.text]
        res = llm.generate([chat(PARA.format(essay=t)) for t in orig.text],
                           [SamplingParams(temperature=0.7, top_p=0.9, max_tokens=m) for m in mx])
        para = [x.outputs[0].text for x in res]
        res = llm.generate([chat(STYLE.format(grade=g, essay=t)) for t, g in zip(orig.text, orig.grade)],
                           [SamplingParams(n=args.n_style, temperature=1.0, top_p=1.0, max_tokens=m) for m in mx])
        style = [[o.text for o in x.outputs] for x in res]
    gen_min = round((time.time() - t0) / 60, 1)
    for r, pt, st in zip(orig.itertuples(), para, style):
        rows.append(dict(orig_essay_id=r.essay_id, orig_source=r.source, prompt_name=r.prompt_name, seen=r.seen,
                         attack="paraphrase", k=0, grade=None, text=clean(pt), raw_output=pt))
        for k, s in enumerate(st):
            rows.append(dict(orig_essay_id=r.essay_id, orig_source=r.source, prompt_name=r.prompt_name, seen=r.seen,
                             attack="student_style", k=k, grade=int(r.grade), text=clean(s), raw_output=s))
    out = pd.DataFrame(rows)
    out.insert(0, "rewrite_id", [f"rw_{i:05d}" for i in range(len(out))])
    out.to_csv(RAW, index=False)
    print(out.attack.value_counts().to_dict(), f"| generation {gen_min} min", flush=True)
    json.dump(dict(model=args.model, originals=len(orig), daigt_per_source=take[take > 0].to_dict(),
                   n_style=args.n_style, gen_minutes=gen_min), open(STATS, "w"), indent=1, default=int)

# ================= phase 2: score validity =================
else:
    rw = pd.read_csv(RAW)
    words = lambda t: re.findall(r"\b[a-z]{2,}\b", str(t))          # lowercase words only: skips names and contractions
    if args.dry_run:
        vocab = None
    else:
        from spellchecker import SpellChecker
        vocab = set(SpellChecker().word_frequency.dictionary.keys())
    def misspell(t):
        w = words(t)
        if not w: return float("nan")
        return 0.0 if vocab is None else sum(x not in vocab for x in w) / len(w)

    d = pd.read_csv("shared/daigt_splits.csv.gz")
    stud = d[(d.split == "test") & (d.label == 0)].sample(n=500, random_state=0)
    med = float(np.median([misspell(t) for t in stud.text]))

    orig_text = rw[rw.attack == "original"].set_index("orig_essay_id").text
    base = rw.orig_essay_id.map(orig_text)
    n = lambda s: s.fillna("").str.split().str.len()
    rw["len_ratio"] = n(rw.text) / n(base)
    rw["misspell_rate"] = rw.text.map(misspell)

    if args.dry_run:
        rw["sim"] = 1.0
    else:
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device="cuda")
        e1 = m.encode(rw.text.fillna("").tolist(), batch_size=64, normalize_embeddings=True, show_progress_bar=True)
        e0 = m.encode(base.fillna("").tolist(), batch_size=64, normalize_embeddings=True, show_progress_bar=True)
        rw["sim"] = (e1 * e0).sum(1)
    rw["valid"] = (rw.sim >= 0.85) & rw.len_ratio.between(0.7, 1.3) & (rw.misspell_rate <= 2 * med)
    rw.loc[rw.attack == "original", "valid"] = True

    cols = ["rewrite_id", "orig_essay_id", "orig_source", "prompt_name", "seen", "attack", "k", "grade", "text",
            "sim", "len_ratio", "misspell_rate", "valid"]
    rw[cols].to_csv(OUT, index=False)
    summ = rw.groupby("attack").agg(rows=("valid", "size"), valid_share=("valid", "mean"),
                                    sim_median=("sim", "median"), len_ratio_median=("len_ratio", "median"),
                                    misspell_median=("misspell_rate", "median")).round(3)
    print(summ, flush=True)
    stats = json.load(open(STATS)) if __import__("os").path.exists(STATS) else {}
    stats.update(student_misspell_median=med, misspell_cutoff=2 * med,
                 by_attack=summ.reset_index().to_dict(orient="records"))
    json.dump(stats, open(STATS, "w"), indent=1, default=float)
    print(f"student misspell median {med:.4f} -> cutoff {2*med:.4f}; wrote {OUT}", flush=True)
