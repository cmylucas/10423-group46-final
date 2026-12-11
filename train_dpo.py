"""DPO + LoRA on GPT-Neo-2.7B: prefer the AI-polished essay (chosen) over the student essay (rejected).

  python train_dpo.py --name smoke --max_steps 10 --n_pairs 50            # smoke test
  python train_dpo.py --name lr1e-5 --lr 1e-5 --epochs 1 --n_pairs 1000    # quick learning-rate sweep run
  python train_dpo.py --name tuned --lr 1e-5                              # final: all pairs, 2 epochs
  python train_dpo.py --name tuned_asg --lr 1e-5 --assignment             # assignment prefix as the prompt
  python train_dpo.py --name tuned_sameasg --lr 1e-5 --sameasg            # ablation: random same-assignment AI essay
Adapters go to /workspace/adapters/{name}; training log to scores/train_{name}.json
"""
import argparse, dataclasses, json, os, time
import numpy as np, pandas as pd, torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig
from trl import DPOConfig, DPOTrainer

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--pairs", default="gen/pairs.csv.gz")
p.add_argument("--sameasg", action="store_true")
p.add_argument("--assignment", action="store_true")
p.add_argument("--n_pairs", type=int, default=0)        # 0 = all
p.add_argument("--lr", type=float, default=1e-5)
p.add_argument("--epochs", type=float, default=2)
p.add_argument("--max_steps", type=int, default=-1)
p.add_argument("--out_root", default="/workspace/adapters")
args = p.parse_args()
torch.manual_seed(0)

# ---------- pairs ----------
asg = pd.read_csv("shared/assignments.csv")
asg["assignment"] = asg.assignment.fillna(asg.prompt_name)
text_of = dict(zip(asg.prompt_name, asg.assignment))
if args.sameasg:
    d = pd.read_csv("shared/daigt_splits.csv.gz").merge(asg[["prompt_name", "seen"]], on="prompt_name")
    d = d[(d.split == "train") & (d.seen == True)]
    w = d.text.str.split().str.len()
    stu = d[(d.label == 0) & w.between(150, 550)].groupby("prompt_name").sample(n=200, random_state=0)
    ai = d[d.label == 1]
    rng = np.random.default_rng(0)
    stu["ai_text"] = [ai[ai.prompt_name == pn].text.iloc[rng.integers(0, (ai.prompt_name == pn).sum())]
                      for pn in stu.prompt_name]
    pairs = stu.rename(columns={"text": "student_text"})[["prompt_name", "student_text", "ai_text"]]
else:
    pairs = pd.read_csv(args.pairs)
if args.n_pairs:
    pairs = pairs.groupby("prompt_name").head(max(1, args.n_pairs // pairs.prompt_name.nunique())).head(args.n_pairs)
pairs = pairs.sample(frac=1, random_state=0).reset_index(drop=True)

tok = AutoTokenizer.from_pretrained("EleutherAI/gpt-neo-2.7B")
tok.pad_token = tok.eos_token
prompt = lambda pn: (f"Assignment: {text_of.get(pn, pn)}\n\nStudent essay:\n" if args.assignment else tok.bos_token)
data = Dataset.from_dict(dict(prompt=[prompt(pn) for pn in pairs.prompt_name],
                              chosen=pairs.ai_text.tolist(), rejected=pairs.student_text.tolist()))
print(f"{len(data)} pairs | assignment prompt: {args.assignment} | same-assignment pairs: {args.sameasg}", flush=True)

# ---------- model + trainer ----------
model = AutoModelForCausalLM.from_pretrained("EleutherAI/gpt-neo-2.7B", torch_dtype=torch.bfloat16)
model.config.pad_token_id = tok.eos_token_id
lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")
cfg = dict(output_dir=f"/workspace/dpo_runs/{args.name}", beta=0.1, learning_rate=args.lr,
           num_train_epochs=args.epochs, max_steps=args.max_steps,
           per_device_train_batch_size=2, gradient_accumulation_steps=4,
           max_length=768 + (384 if args.assignment else 8), max_prompt_length=384 if args.assignment else 8,
           max_completion_length=768, bf16=True, gradient_checkpointing=True,
           gradient_checkpointing_kwargs={"use_reentrant": False}, logging_steps=10, save_strategy="no",
           report_to="none", seed=0, lr_scheduler_type="cosine", warmup_ratio=0.05)
fields = {f.name for f in dataclasses.fields(DPOConfig)}
dropped = [k for k in cfg if k not in fields]
if dropped: print("DPOConfig in this TRL version has no", dropped, "- skipped", flush=True)
targs = DPOConfig(**{k: v for k, v in cfg.items() if k in fields})
try:
    trainer = DPOTrainer(model=model, ref_model=None, args=targs, train_dataset=data, processing_class=tok, peft_config=lora)
except TypeError:   # older TRL
    trainer = DPOTrainer(model=model, ref_model=None, args=targs, train_dataset=data, tokenizer=tok, peft_config=lora)

t0 = time.time()
trainer.train()
mins = (time.time() - t0) / 60
out = os.path.join(args.out_root, args.name)
trainer.model.save_pretrained(out)
logs = trainer.state.log_history
last = [l for l in logs if "loss" in l][-3:]
summary = dict(name=args.name, lr=args.lr, epochs=args.epochs, n_pairs=len(data), assignment=args.assignment,
               sameasg=args.sameasg, train_minutes=round(mins, 1), gpu=torch.cuda.get_device_name(0),
               final=[{k: l.get(k) for k in ("step", "loss", "rewards/accuracies", "rewards/margins")} for l in last])
os.makedirs("scores", exist_ok=True)
json.dump(dict(summary=summary, log=logs), open(f"scores/train_{args.name}.json", "w"), indent=1, default=str)
print(json.dumps(summary, indent=1, default=str), "\nsaved adapter ->", out, flush=True)
