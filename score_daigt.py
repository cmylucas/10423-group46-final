import argparse, os, sys, time
import pandas as pd, torch
sys.path.insert(0, "/workspace/fast-detect-gpt/scripts")
from model import load_model, load_tokenizer
from fast_detect_gpt import get_sampling_discrepancy_analytic

p = argparse.ArgumentParser()
p.add_argument("--setting", choices=["two", "one"], required=True)  # two: GPT-J samples + GPT-Neo scores; one: GPT-Neo for both
p.add_argument("--max_tokens", type=int, default=512)
p.add_argument("--test_sample", type=int, default=0)               # 0 = whole test set
p.add_argument("--out", required=True)
p.add_argument("--splits_file", default="/workspace/data/daigt_splits.csv")
p.add_argument("--cache_dir", default="/workspace/hf_cache")
args = p.parse_args()

df = pd.read_csv(args.splits_file)
test = df[df.split == "test"]
if args.test_sample:
    test = test.sample(n=min(args.test_sample, len(test)), random_state=0)
todo = pd.concat([df[df.split == "calibration"], test])
done = set(pd.read_csv(args.out, usecols=["essay_id"]).essay_id) if os.path.exists(args.out) else set()
todo = todo[~todo.essay_id.isin(done)]
print(f"{len(todo)} essays to score ({len(done)} already done)", flush=True)

dev = "cuda"
score_name = "gpt-neo-2.7B"
samp_name = "gpt-j-6B" if args.setting == "two" else score_name
score_tok = load_tokenizer(score_name, args.cache_dir)
score_model = load_model(score_name, dev, args.cache_dir).eval()
if samp_name != score_name:
    samp_tok = load_tokenizer(samp_name, args.cache_dir)
    samp_model = load_model(samp_name, dev, args.cache_dir).eval()

def tok(t, text):
    return t(text, truncation=True, max_length=args.max_tokens, return_tensors="pt", return_token_type_ids=False).to(dev)

rows, t_start = [], time.time()
def flush():
    global rows
    if rows:
        pd.DataFrame(rows).to_csv(args.out, mode="a", header=not os.path.exists(args.out), index=False)
        rows = []

with torch.no_grad():
    for i, r in enumerate(todo.itertuples(index=False), 1):
        torch.cuda.synchronize(); t0 = time.time()
        x = tok(score_tok, str(r.text))
        labels = x.input_ids[:, 1:]
        if labels.shape[1] < 2:
            fdg = ll_mean = logrank = float("nan")
        else:
            logits_score = score_model(**x).logits[:, :-1]
            if samp_name == score_name:
                logits_ref = logits_score
            else:
                x2 = tok(samp_tok, str(r.text))
                assert torch.equal(x2.input_ids[:, 1:], labels), "tokenizers disagree"
                logits_ref = samp_model(**x2).logits[:, :-1]
            fdg = float(get_sampling_discrepancy_analytic(logits_ref, logits_score, labels))
            lp = torch.log_softmax(logits_score.float(), dim=-1)
            ll = lp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
            ll_mean = ll.mean().item()
            ranks = (lp > ll.unsqueeze(-1)).sum(-1) + 1
            logrank = -torch.log(ranks.float()).mean().item()
        torch.cuda.synchronize()
        rows.append(dict(essay_id=r.essay_id, split=r.split, label=r.label, source=r.source,
                         prompt_name=r.prompt_name, n_tokens=labels.shape[1] + 1,
                         fdg=fdg, likelihood=ll_mean, logrank=logrank, sec=time.time() - t0))
        if i % 200 == 0:
            flush()
            el = time.time() - t_start
            print(f"{i}/{len(todo)}  {el/i:.3f}s/essay  ~{(len(todo)-i)*el/i/60:.0f} min left", flush=True)
flush()
print("DONE", flush=True)
