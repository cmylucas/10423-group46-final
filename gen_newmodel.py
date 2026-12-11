"""Task 2: test essays from AI model families absent from DAIGT (Gemma-2-9B, Phi-3.5-mini).

Run once per model, then merge:
  python gen_newmodel.py --model google/gemma-2-9b-it --tag gemma
  python gen_newmodel.py --model microsoft/Phi-3.5-mini-instruct --tag phi
  python gen_newmodel.py --merge
Quick test:  python gen_newmodel.py --model google/gemma-2-9b-it --tag gemma --per_asg 2 --keep_per_asg 2 --suffix _test
"""
import argparse, json, re, time
import numpy as np, pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--model")
p.add_argument("--tag")                                   # gemma / phi
p.add_argument("--per_asg", type=int, default=56)         # generated per assignment (a few spare)
p.add_argument("--keep_per_asg", type=int, default=50)    # kept per assignment -> 15 x 50 = 750
p.add_argument("--suffix", default="")
p.add_argument("--merge", action="store_true")
p.add_argument("--dry_run", action="store_true")
args = p.parse_args()

SOURCE = {"gemma": "gemma-2-9b-it", "phi": "phi-3.5-mini-instruct"}

if args.merge:
    parts = [pd.read_csv(f"gen/newmodel_{t}.csv.gz") for t in ("gemma", "phi")]
    out = pd.concat(parts, ignore_index=True)
    out.to_csv("gen/newmodel_test.csv.gz", index=False)
    print(out.groupby(["source", "seen"]).size())
    print("wrote gen/newmodel_test.csv.gz", len(out))
    raise SystemExit

PROMPT = ("You are a grade-{grade} student. Write an essay for this assignment. About {words} words. "
          "Return only the essay.\n\nAssignment: {assignment}")

a = pd.read_csv("shared/assignments.csv")
a["assignment"] = a.assignment.fillna(a.prompt_name)
rng = np.random.default_rng(0 if args.tag == "gemma" else 1)   # seed 0 (and 1 for the second model, so prompts differ)
jobs = []
for _, r in a.iterrows():
    for _ in range(args.per_asg):
        jobs.append(dict(prompt_name=r.prompt_name, seen=r.seen, assignment=r.assignment,
                         grade=int(rng.integers(6, 13)), target_words=int(rng.integers(30, 61)) * 10))
jobs = pd.DataFrame(jobs)
print(f"{len(jobs)} prompts for {args.model}", flush=True)

t0 = time.time()
if args.dry_run:
    outs = ["Here's an essay:\n\n**My Essay Title**\n\n" + " ".join(["word."] * w) + "\n\nWord count: 400"
            for w in jobs.target_words]
else:
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    llm = LLM(args.model, dtype="bfloat16", max_model_len=4096, seed=0, gpu_memory_utilization=0.9)
    prompts = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(
                   grade=j.grade, words=j.target_words, assignment=j.assignment)}],
               tokenize=False, add_generation_prompt=True) for j in jobs.itertuples()]
    params = [SamplingParams(temperature=0.8, top_p=0.95, max_tokens=int(j.target_words * 2) + 100)
              for j in jobs.itertuples()]
    outs = [r.outputs[0].text for r in llm.generate(prompts, params)]
gen_sec = time.time() - t0
print(f"generated {len(outs)} in {gen_sec/60:.1f} min", flush=True)

PRE = re.compile(r"^\s*(?:sure|certainly|of course|absolutely|okay|ok|here(?:'s| is| are)|below is)\b[^\n]*(?:\n|$)", re.I)
TITLE = re.compile(r"^\s*(?:#+[^\n]*|\*\*[^*\n]{1,100}\*\*|title:[^\n]*)\s*\n", re.I)
TAIL = re.compile(r"\n\s*(?:-{3,}|\(?word count|\*{0,2}note\b|i hope this|let me know)[\s\S]*$", re.I)
REFUSE = re.compile(r"^\W*(?:i'?m sorry|i am sorry|i cannot|i can'?t (?:help with|help you|assist|fulfill|comply|do that)|as an ai)", re.I)

def clean(x):
    x = x.strip()
    x = PRE.sub("", x, count=1).strip()
    for _ in range(2):                                   # leading title line(s)
        x = TITLE.sub("", x + "\n", count=1).strip()
    lines = x.split("\n")                                # plain short first line with no end punctuation = title
    if len(lines) > 2 and len(lines[0].split()) <= 12 and not re.search(r"[.!?:\"]\s*$", lines[0]) and lines[1].strip() == "":
        x = "\n".join(lines[2:]).strip()
    x = TAIL.sub("", x).strip()
    return x.replace("**", "").strip()

jobs["raw_output"] = outs
jobs["text"] = [clean(o) for o in outs]
jobs["n_words"] = jobs.text.str.split().str.len()
jobs["ok"] = ~jobs.text.map(lambda t: bool(REFUSE.search(t))) & (jobs.n_words >= 150)
jobs.to_csv(f"gen/newmodel_{args.tag}_raw{args.suffix}.csv.gz", index=False)

kept = jobs[jobs.ok].groupby("prompt_name").head(args.keep_per_asg).reset_index(drop=True)
kept["essay_id"] = [f"{args.tag}_{i:04d}" for i in range(len(kept))]
kept["split"], kept["label"], kept["source"] = "test_new", 1, SOURCE.get(args.tag, args.model)
kept[["essay_id", "split", "label", "source", "prompt_name", "seen", "grade", "target_words", "text"]] \
    .to_csv(f"gen/newmodel_{args.tag}{args.suffix}.csv.gz", index=False)

stats = dict(model=args.model, generated=len(jobs), dropped=int((~jobs.ok).sum()), kept=len(kept),
             min_kept_per_assignment=int(kept.prompt_name.value_counts().min()),
             median_words=float(kept.n_words.median()), gen_minutes=round(gen_sec / 60, 1))
print(json.dumps(stats, indent=1))
json.dump(stats, open(f"gen/newmodel_{args.tag}_stats{args.suffix}.json", "w"), indent=1)
