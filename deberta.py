# DeBERTa-v3-base supervised reference detector.
# Trains on DAIGT train split (10 seen assignments only), scores calibration+test (and dev),
# and any generated files in gen/ if present. Re-running skips training if the model exists.
import os, glob, pandas as pd, numpy as np
from datasets import Dataset
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          TrainingArguments, Trainer, DataCollatorWithPadding)

M = "microsoft/deberta-v3-base"
P = "/workspace/project"
MODEL_DIR = "/workspace/deberta_model"
os.makedirs(f"{P}/scores", exist_ok=True)

s = pd.read_csv("/workspace/data/daigt_splits.csv")
a = pd.read_csv(f"{P}/shared/assignments.csv")
seen = set(a.prompt_name[a.seen.astype(str) == "True"])
print("seen assignments:", len(seen))

tok = AutoTokenizer.from_pretrained(M)
def ds(d):
    cols = {"text": d.text.astype(str).tolist()}
    if "label" in d: cols["label"] = d.label.astype(int).tolist()
    return Dataset.from_dict(cols).map(lambda b: tok(b["text"], truncation=True, max_length=512),
                                       batched=True, remove_columns=["text"])

args = TrainingArguments(f"{P}/deberta_tmp", per_device_train_batch_size=16, per_device_eval_batch_size=64,
                         learning_rate=2e-5, num_train_epochs=1, warmup_ratio=0.1, weight_decay=0.01,
                         bf16=True, logging_steps=50, save_strategy="no", report_to=[], seed=0)

if os.path.exists(MODEL_DIR):
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    t = Trainer(model=model, args=args, data_collator=DataCollatorWithPadding(tok))
else:
    tr = s[(s.split == "train") & s.prompt_name.isin(seen)]
    print("training essays:", len(tr), "AI share:", tr.label.mean().round(3))
    model = AutoModelForSequenceClassification.from_pretrained(M, num_labels=2)
    t = Trainer(model=model, args=args, train_dataset=ds(tr), data_collator=DataCollatorWithPadding(tok))
    t.train()
    t.save_model(MODEL_DIR); tok.save_pretrained(MODEL_DIR)

def score(d, name):
    p = t.predict(ds(d)).predictions
    out = d.drop(columns=["text"]).assign(deberta=p[:, 1] - p[:, 0])  # logit margin, higher = more AI
    out.to_csv(f"{P}/scores/deberta__{name}.csv.gz", index=False)
    print("wrote", name, len(out))

score(s[s.split.isin(["calibration", "test"])], "calib_test")
score(s[s.split == "dev"], "dev")
for f, name in [("newmodel_test", "newmodel"), ("rewrites", "rewrites")]:
    g = glob.glob(f"{P}/gen/{f}.csv*")
    if g: score(pd.read_csv(g[0]), name)
print("DONE")