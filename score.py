"""Score any CSV of texts with Fast-DetectGPT (one-model setting, GPT-Neo-2.7B), optionally
with a LoRA adapter and/or the assignment shown before the essay.

Examples
  # check: must reproduce results/scores_one.csv
  python score.py --detector base --ids test --limit 50 --out scores/check_base.csv.gz
  # main runs
  python score.py --detector base_asg  --assignment real --ids calibration,test --out scores/base_asg__calib_test.csv.gz
  python score.py --detector tuned --adapter /workspace/adapters/tuned --ids calibration,test --out scores/tuned__calib_test.csv.gz
  python score.py --detector tuned --adapter /workspace/adapters/tuned --input gen/rewrites.csv.gz --out scores/tuned__rewrites.csv.gz
--assignment: none | real | generic | wrong (wrong = the next assignment in sorted order)
"""
import argparse, os, sys, time
import pandas as pd, torch

p = argparse.ArgumentParser()
p.add_argument("--input", default="shared/daigt_splits.csv.gz")
p.add_argument("--ids", default="")                     # comma-separated splits to keep, e.g. calibration,test ('' = all rows)
p.add_argument("--adapter", default="")                 # LoRA folder; merged into GPT-Neo for speed
p.add_argument("--frozen_sampler", action="store_true") # with --adapter: original GPT-Neo = sampling model, tuned = scoring model
p.add_argument("--assignment", choices=["none", "real", "generic", "wrong"], default="none")
p.add_argument("--detector", required=True)
p.add_argument("--out", required=True)                  # .csv.gz; a plain .csv is written while running (resumable)
p.add_argument("--max_tokens", type=int, default=512)   # essay tokens (the prefix does not count)
p.add_argument("--limit", type=int, default=0)          # score only the first N rows (sample, seed 0), for checks
p.add_argument("--cache_dir", default="/workspace/hf_cache")
p.add_argument("--fdg_repo", default="/workspace/fast-detect-gpt/scripts")
args = p.parse_args()

sys.path.insert(0, args.fdg_repo)
from model import load_model, load_tokenizer
from fast_detect_gpt import get_sampling_discrepancy_analytic

# ---------- data ----------
df = pd.read_csv(args.input)
idcol = "rewrite_id" if "rewrite_id" in df.columns else "essay_id"
if args.ids and "split" in df.columns:
    df = df[df.split.isin(args.ids.split(","))]
if "label" not in df.columns: df["label"] = 1          # rewrites: all AI
if "split" not in df.columns: df["split"] = os.path.basename(args.input).split(".")[0]
asg = pd.read_csv("shared/assignments.csv")
asg["assignment"] = asg.assignment.fillna(asg.prompt_name)
if "seen" not in df.columns:
    df = df.merge(asg[["prompt_name", "seen"]], on="prompt_name", how="left")
if args.limit:
    df = df.sample(n=min(args.limit, len(df)), random_state=0)

names = sorted(asg.prompt_name)
text_of = dict(zip(asg.prompt_name, asg.assignment))
wrong_of = {n: text_of[names[(i + 1) % len(names)]] for i, n in enumerate(names)}
def prefix(prompt_name):
    if args.assignment == "none": return ""
    a = {"real": text_of.get(prompt_name, prompt_name), "generic": "Write an essay.",
         "wrong": wrong_of.get(prompt_name, "Write an essay.")}[args.assignment]
    return f"Assignment: {a}\n\nStudent essay:\n"

keep = [c for c in df.columns if c not in ("text", "raw_output", "assignment")]
tmp = args.out[:-3] if args.out.endswith(".gz") else args.out
os.makedirs(os.path.dirname(tmp) or ".", exist_ok=True)
done = set(pd.read_csv(tmp, usecols=[idcol])[idcol].astype(str)) if os.path.exists(tmp) else set()
todo = df[~df[idcol].astype(str).isin(done)]
print(f"[{args.detector}] {len(todo)} texts to score ({len(done)} already done)", flush=True)

# ---------- model ----------
dev = "cuda"
tok = load_tokenizer("gpt-neo-2.7B", args.cache_dir)
model = load_model("gpt-neo-2.7B", dev, args.cache_dir)
sampler = None
if args.frozen_sampler:
    assert args.adapter, "--frozen_sampler needs --adapter"
    sampler = load_model("gpt-neo-2.7B", dev, args.cache_dir).eval()     # untouched copy = sampling model
    print("frozen sampling model: original GPT-Neo-2.7B", flush=True)
if args.adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    print("merged adapter", args.adapter, "(scoring model)" if sampler is not None else "", flush=True)
model.eval()

def enc(text, trunc):
    kw = dict(truncation=True, max_length=args.max_tokens) if trunc else {}
    return tok(text, return_tensors="pt", return_token_type_ids=False, **kw).input_ids

rows, t_start = [], time.time()
def flush():
    global rows
    if rows:
        pd.DataFrame(rows).to_csv(tmp, mode="a", header=not os.path.exists(tmp), index=False); rows = []

with torch.no_grad():
    for i, r in enumerate(todo.to_dict("records"), 1):
        torch.cuda.synchronize(); t0 = time.time()
        e = enc(str(r["text"]), True)
        pre = prefix(r.get("prompt_name"))
        if pre:
            pi = enc(pre, False)
            ids, start = torch.cat([pi, e], 1).to(dev), pi.shape[1] - 1   # first scored label = first essay token
        else:
            ids, start = e.to(dev), 0                                     # identical to score_daigt.py
        labels = ids[:, 1:][:, start:]
        if labels.shape[1] < 2:
            fdg = ll_mean = logrank = float("nan")
        else:
            am = torch.ones_like(ids)
            logits = model(input_ids=ids, attention_mask=am).logits[:, :-1][:, start:]
            ref = sampler(input_ids=ids, attention_mask=am).logits[:, :-1][:, start:] if sampler is not None else logits
            fdg = float(get_sampling_discrepancy_analytic(ref, logits, labels))
            lp = torch.log_softmax(logits.float(), dim=-1)
            ll = lp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
            ll_mean = ll.mean().item()
            logrank = -torch.log(((lp > ll.unsqueeze(-1)).sum(-1) + 1).float()).mean().item()
        torch.cuda.synchronize()
        out = {c: r.get(c) for c in keep}
        out.update(detector=args.detector, n_tokens=e.shape[1], fdg=fdg, likelihood=ll_mean, logrank=logrank,
                   sec=time.time() - t0)
        rows.append(out)
        if i % 200 == 0:
            flush(); el = time.time() - t_start
            print(f"{i}/{len(todo)}  {el/i:.3f}s/text  ~{(len(todo)-i)*el/i/60:.0f} min left", flush=True)
flush()
res = pd.read_csv(tmp)
res.to_csv(args.out if args.out.endswith(".gz") else args.out + ".gz", index=False)
print(f"DONE {len(res)} rows -> {args.out}", flush=True)