#!/usr/bin/env python
"""Local training script for B12 TransformerEncoder (AG News 4-class).

Trains the submitted implementation in ``submission/student.py`` and saves the
best checkpoint (by local test accuracy) as ``transformer_encoder.pth`` so the
export tool can package it as ``model.pt``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent
SUB = ROOT / "submission"
sys.path.insert(0, str(SUB))

import dataset  # noqa: E402
import student  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--out-dir", type=str, default=str(ROOT / "results_baseline"))
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    student.set_seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_loader, test_loader, vocab = dataset.load_data(
        batch_size=args.batch_size, seed=args.seed
    )
    model = student.TransformerEncoder(len(vocab))
    print(f"vocab={len(vocab)} params={student.count_parameters(model)}", flush=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_acc = 0.0
    best_epoch = 0
    history = []
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        n = 0
        for x, y in train_loader:
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n += 1
        scheduler.step()
        avg_loss = total_loss / n
        acc = student.evaluate(model, test_loader)
        history.append({"epoch": epoch, "loss": round(avg_loss, 4), "test_acc": round(acc, 4)})
        print(
            f"Epoch {epoch:2d}/{args.epochs} | Loss: {avg_loss:.4f} | Test Acc: {acc:.4f} | "
            f"elapsed {time.time() - t0:.1f}s | lr {optimizer.param_groups[0]['lr']:.2e}",
            flush=True,
        )
        if acc > best_acc:
            best_acc = acc
            best_epoch = epoch
            torch.save(model.state_dict(), out_dir / "transformer_encoder.pth")

    torch.save(model.state_dict(), out_dir / "transformer_encoder_final.pth")
    metrics = {
        "best_test_accuracy": round(best_acc, 4),
        "best_epoch": best_epoch,
        "last_test_accuracy": history[-1]["test_acc"] if history else None,
        "vocab_size": len(vocab),
        "parameters": student.count_parameters(model),
        "train_seconds": round(time.time() - t0, 2),
        "history": history,
    }
    (out_dir / "train_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
