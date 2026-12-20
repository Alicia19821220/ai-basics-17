# -*- coding: utf-8 -*-
"""本地 BERT-base AG News 微调（CPU）。导入 submission/student.py 的 BertClassifier，
把 MODEL_NAME 指向已下载的本地权重目录，避免联网。"""
import argparse, json, math, os, random, sys, time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
SUB = HERE / "submission"
PRETRAINED = HERE / "pretrained" / "bert-base-uncased"

sys.path.insert(0, str(SUB))
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import BertTokenizer

import dataset
import student as stu

stu.MODEL_NAME = str(PRETRAINED)


class PreTokDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return {
            "input_ids": self.encodings["input_ids"][i],
            "attention_mask": self.encodings["attention_mask"][i],
            "label": self.labels[i],
        }


def collate(batch):
    maxlen = max(len(x["input_ids"]) for x in batch)
    B = len(batch)
    ids = torch.zeros(B, maxlen, dtype=torch.long)
    mask = torch.zeros(B, maxlen, dtype=torch.long)
    labels = torch.empty(B, dtype=torch.long)
    for i, x in enumerate(batch):
        L = len(x["input_ids"])
        ids[i, :L] = x["input_ids"]
        mask[i, :L] = x["attention_mask"]
        labels[i] = x["label"]
    return {"input_ids": ids, "attention_mask": mask, "label": labels}


def encode(texts, labels, tokenizer, max_len):
    out = {"input_ids": [], "attention_mask": [], "label": []}
    for t, y in zip(texts, labels):
        e = tokenizer(t, truncation=True, max_length=max_len, padding=False)
        out["input_ids"].append(torch.tensor(e["input_ids"], dtype=torch.long))
        out["attention_mask"].append(torch.tensor(e["attention_mask"], dtype=torch.long))
        out["label"].append(int(y))
    return PreTokDataset(out, out["label"])


class MeteredLoader:
    """按长度分桶的 batch 序列（每 epoch 打乱 batch 次序）。"""
    def __init__(self, ds, batch_size, shuffle=True, bucket=True, seed=0):
        self.ds = ds
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.bucket = bucket
        self.seed = seed
        self.epoch = 0

    def __len__(self):
        return (len(self.ds) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        self.epoch += 1
        n = len(self.ds)
        idx = list(range(n))
        if self.shuffle:
            rng = random.Random(self.seed + self.epoch)
            rng.shuffle(idx)
            if self.bucket:
                lens = [len(self.ds.encodings["input_ids"][i]) for i in idx]
                order = sorted(range(len(idx)), key=lambda k: lens[k])
                idx = [idx[k] for k in order]
            batches = [idx[i:i + self.batch_size] for i in range(0, n, self.batch_size)]
            rng.shuffle(batches)
        else:
            batches = [idx[i:i + self.batch_size] for i in range(0, n, self.batch_size)]
        for b in batches:
            yield collate([self.ds[i] for i in b])


@torch.no_grad()
def evaluate(model, ds, batch_size, device):
    model.eval()
    correct = total = 0
    t0 = time.time()
    loader = MeteredLoader(ds, batch_size, shuffle=False, bucket=False)
    for batch in loader:
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)
        logits = model(ids, mask)
        pred = logits.argmax(dim=1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)
    return 100.0 * correct / max(total, 1), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-train-samples", type=int, default=8000)
    ap.add_argument("--test-size", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--warmup-ratio", type=float, default=0.1)
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--no-bucket", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cpu")
    out_dir = HERE / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    train, test = dataset.load_benchmark(args.max_train_samples, args.test_size, args.seed)
    print(f"train={len(train['texts'])} test={len(test['texts'])} lr={args.lr} epochs={args.epochs} batch={args.batch_size}", flush=True)

    tokenizer = BertTokenizer.from_pretrained(str(PRETRAINED))
    t0 = time.time()
    train_ds = encode(train["texts"], train["labels"], tokenizer, args.max_len)
    test_ds = encode(test["texts"], test["labels"], tokenizer, args.max_len)
    print(f"tokenized in {time.time()-t0:.1f}s", flush=True)

    model = stu.BertClassifier().to(device)
    print(f"params={stu.count_parameters(model):,}", flush=True)

    loader = MeteredLoader(train_ds, args.batch_size, shuffle=True,
                           bucket=not args.no_bucket, seed=args.seed)
    total_steps = args.epochs * len(loader)
    warmup = int(total_steps * args.warmup_ratio)

    def lr_lambda(step):
        if step < warmup:
            return (step + 1) / max(warmup, 1)
        return max(0.0, (total_steps - step) / max(total_steps - warmup, 1))

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    criterion = nn.CrossEntropyLoss()

    history = []
    best_acc = -1.0
    res_dir = SUB / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        n_seen = 0
        step = 0
        t_ep = time.time()
        for batch in loader:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)
            optimizer.zero_grad()
            logits = model(ids, mask)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            bs = labels.size(0)
            total_loss += loss.item() * bs
            n_seen += bs
            step += 1
            if step % 50 == 0 or step == len(loader):
                print(f"  epoch {epoch} step {step}/{len(loader)} loss={total_loss/n_seen:.4f} "
                      f"lr={scheduler.get_last_lr()[0]:.2e} elapsed={time.time()-t_ep:.0f}s", flush=True)
            if step >= total_steps:
                break
        avg_loss = total_loss / n_seen
        acc, dt = evaluate(model, test_ds, args.batch_size, device)
        print(f"Epoch {epoch}/{args.epochs} loss={avg_loss:.4f} local_test_acc={acc:.2f}% eval_time={dt:.1f}s epoch_time={time.time()-t_ep:.0f}s", flush=True)
        history.append({"epoch": epoch, "loss": avg_loss, "local_test_acc": acc})
        torch.save(model.state_dict(), out_dir / "bert_classifier.pth")
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), res_dir / "bert_classifier.pth")

    # submission/results/bert_classifier.pth 为最佳本地测试准确率模型，供 local_train_basic.py 导出
    metrics = {
        "model": "BertClassifier (bert-base-uncased)",
        "train_samples": len(train["texts"]),
        "test_samples": len(test["texts"]),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "max_len": args.max_len,
        "local_test_accuracy": history[-1]["local_test_acc"] if history else None,
        "history": history,
        "parameters": stu.count_parameters(model),
    }
    (out_dir / "bert_finetune_results.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print("DONE", json.dumps(metrics, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
