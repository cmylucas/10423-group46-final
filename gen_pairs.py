"""Task 1: build (student essay, AI-polished essay) training pairs.

Usage:
  python gen_pairs.py --model meta-llama/Llama-3.1-8B-Instruct --per_asg 5 --out gen/pairs_test.csv.gz   # quick test
  python gen_pairs.py --model meta-llama/Llama-3.1-8B-Instruct                                           # full run
"""
import argparse, json, re, time
import numpy as np, pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
p.add_argument("--per_asg", type=int, default=230)     # generated per seen assignment
p.add_argument("--keep_per_asg", type=int, default=200)  # kept per assignment after filtering (10 x 200 = 2,000)
p.add_argument("--max_words", type=int, default=550)   # skip very long essays (DPO cuts at 768 tokens anyway)
p.add_argument("--min_words", type=int, default=150)
p.add_argument("--out", default="gen/pairs.csv.gz")
p.add_argument("--raw_out", default="gen/pairs_raw.csv.gz")
p.add_argument("--dry_run", action="store_true")       # no model: copies the essay, to test the pipeline
args = p.parse_args()

PROMPT = ("Improve the writing of this essay; keep every argument and roughly the same length. "
          "Return only the essay.\n\n{essay}")

# ---------- 1. pick student essays ----------
d = pd.read_csv("shared/daigt_splits.csv.gz")
a = pd.read_csv("shared/assignments.csv")
g = pd.read_csv("results/human_groups.csv")
d = d.merge(a[["prompt_name", "seen"]], on="prompt_name").merge(g, on="essay_id", how="left")
d["n_words"] = d.text.str.split().str.len()
pool = d[(d.split == "train") & (d.label == 0) & (d.seen == True)
         & d.n_words.between(args.min_words, args.max_words)]

picked = []
for name, grp in pool.groupby("prompt_name"):
    grp = grp.sample(frac=1, random_state=0)                        # shuffle (seed 0)
    grp["gkey"] = grp.grade_level.fillna(-1)
    grp["r"] = grp.groupby("gkey").cumcount()                       # interleave grades: 1st of each grade, then 2nd, ...
    picked.append(grp.sort_values(["r", "gkey"]).head(args.per_asg))
picked = pd.concat(picked).reset_index(drop=True)
print(f"picked {len(picked)} student essays from {picked.prompt_name.nunique()} assignments", flush=True)
print(picked.grade_level.value_counts(dropna=False).sort_index().to_dict(), flush=True)

# ---------- 2. generate ----------
t0 = time.time()
if args.dry_run:
    outs = ["Sure, here is the improved essay:\n\n" + t for t in picked.text]
else:
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    llm = LLM(args.model, dtype="bfloat16", max_model_len=4096, seed=0, gpu_memory_utilization=0.9)
    prompts, params = [], []
    for t in picked.text:
        msgs = [{"role": "user", "content": PROMPT.format(essay=t)}]
        prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        n_tok = len(tok(t).input_ids)
        params.append(SamplingParams(temperature=0.7, top_p=0.9, max_tokens=int(1.5 * n_tok) + 32))
    res = llm.generate(prompts, params)
    outs = [r.outputs[0].text for r in res]
gen_sec = time.time() - t0
print(f"generated {len(outs)} in {gen_sec/60:.1f} min", flush=True)

# ---------- 3. clean + filter ----------
PRE = re.compile(r"^\s*(sure|certainly|of course|absolutely|here('s| is| are)|below is|i have|i've|the following)\b.*?(:|\n)",
                 re.I | re.S)
NOTE = re.compile(r"\n\s*(?:-{3,}|\*{0,2}(?:note|changes|i made|improvements|key changes|let me know)\b).*$",
                  re.I | re.S)
REFUSE = re.compile(r"^\W*(?:i'?m sorry|i am sorry|i cannot|i can'?t (?:help with|help you|assist|fulfill|comply|do that)|as an ai)", re.I)

def clean(x):
    x = x.strip()
    x = PRE.sub("", x, count=1).strip()                  # leading "Here is the improved essay:"
    x = NOTE.sub("", x).strip()                          # trailing "Note: I changed ..."
    x = re.sub(r"^(#+ .*|\*\*[^*\n]{1,80}\*\*)\s*\n", "", x).strip()  # leading markdown title
    x = x.replace("**", "").strip()
    if len(x) > 1 and x[0] == x[-1] == '"' and x.count('"') == 2:   # whole essay wrapped in quotes
        x = x[1:-1].strip()
    return x

raw = picked[["essay_id", "prompt_name", "grade_level", "text", "n_words"]].rename(columns={"text": "student_text"})
raw["raw_output"] = outs
raw["ai_text"] = [clean(o) for o in outs]
raw["refusal"] = raw.ai_text.map(lambda t: bool(REFUSE.search(t))) | (raw.ai_text.str.split().str.len().fillna(0) < 50)
raw["len_ratio"] = raw.ai_text.str.split().str.len() / raw.n_words
raw["ok"] = ~raw.refusal & raw.len_ratio.between(0.85, 1.15)
raw["ai_model"] = args.model if not args.dry_run else "dry_run"
raw.to_csv(args.raw_out, index=False)

kept = raw[raw.ok].groupby("prompt_name").head(args.keep_per_asg).reset_index(drop=True)
kept.insert(0, "pair_id", [f"pair_{i:05d}" for i in range(len(kept))])
kept[["pair_id", "essay_id", "prompt_name", "grade_level", "student_text", "ai_text", "ai_model", "len_ratio"]] \
    .to_csv(args.out, index=False)

stats = dict(model=args.model, generated=len(raw), refusals=int(raw.refusal.sum()),
             failed_length=int((~raw.refusal & ~raw.ok).sum()), passed=int(raw.ok.sum()), kept=len(kept),
             kept_per_assignment=kept.prompt_name.value_counts().to_dict(),
             median_len_ratio=float(raw.len_ratio.median()), gen_minutes=round(gen_sec / 60, 1))
print(json.dumps(stats, indent=1))
json.dump(stats, open(args.out.replace(".csv.gz", "_stats.json"), "w"), indent=1)
