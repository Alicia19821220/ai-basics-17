#!/usr/bin/env python
"""Final training for B11: GCN + transductive self-training.

Uses only the 1624 labeled nodes (label_mask) for ground-truth supervision.
Stage 1: train 60 epochs on labeled nodes (Adam lr=0.01, wd=5e-3, dropout=0.3).
Stage 2: pseudo-label unlabeled nodes with confidence >= 0.9, retrain from
scratch with loss = CE(train) + 0.5 * CE(pseudo).
"""
from __future__ import annotations

import json
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "submission"))
import dataset  # noqa: E402
import student  # noqa: E402

LR = 0.01
WD = 0.005
DROPOUT = 0.3
STAGE1_EPOCHS = 60
STAGE2_EPOCHS = 60
THRESHOLD = 0.9
PSEUDO_W = 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="results_final")
    args = ap.parse_args()
    seed = args.seed
    torch.manual_seed(seed)
    np.random.seed(seed)

    x, adj, y = dataset.load_cora()
    # label_mask == split_data(2708, 42) train_mask
    train_mask, val_mask, test_mask = student.split_data(x.shape[0], 42)
    print("train labels:", int(train_mask.sum()))
    # split_data() reseeds torch to 42, reseed the model/dropout RNG afterwards
    torch.manual_seed(seed)
    np.random.seed(seed)

    # ---- stage 1 ----
    m1 = student.GCN(x.shape[1], 16, 7, dropout=DROPOUT)
    opt = torch.optim.Adam(m1.parameters(), lr=LR, weight_decay=WD)
    for epoch in range(1, STAGE1_EPOCHS + 1):
        m1.train()
        opt.zero_grad()
        out = m1(x, adj)
        loss = F.cross_entropy(out[train_mask], y[train_mask])
        loss.backward()
        opt.step()
    m1.eval()
    with torch.no_grad():
        out = m1(x, adj)
        prob = F.softmax(out, dim=1)
        conf, pred = prob.max(dim=1)
    pseudo = (~train_mask) & (conf >= THRESHOLD)
    print(f"stage1 loss={loss.item():.4f} train_acc="
          f"{(out.argmax(1)[train_mask] == y[train_mask]).float().mean().item():.4f}")
    print(f"pseudo count={int(pseudo.sum())} / unlabeled={int((~train_mask).sum())}")

    # ---- stage 2 ----
    torch.manual_seed(seed)
    np.random.seed(seed)
    m2 = student.GCN(x.shape[1], 16, 7, dropout=DROPOUT)
    opt = torch.optim.Adam(m2.parameters(), lr=LR, weight_decay=WD)
    for epoch in range(1, STAGE2_EPOCHS + 1):
        m2.train()
        opt.zero_grad()
        out = m2(x, adj)
        loss = F.cross_entropy(out[train_mask], y[train_mask])
        loss = loss + PSEUDO_W * F.cross_entropy(out[pseudo], pred[pseudo])
        loss.backward()
        opt.step()
    m2.eval()
    with torch.no_grad():
        out = m2(x, adj)
        train_acc = (out.argmax(1)[train_mask] == y[train_mask]).float().mean().item()
    print(f"stage2 loss={loss.item():.4f} train_acc={train_acc:.4f}")

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(m2.state_dict(), out_dir / "gcn_model.pth")
    (out_dir / "meta.json").write_text(json.dumps({
        "seed": seed, "lr": LR, "wd": WD, "dropout": DROPOUT,
        "stage1_epochs": STAGE1_EPOCHS, "stage2_epochs": STAGE2_EPOCHS,
        "threshold": THRESHOLD, "pseudo_weight": PSEUDO_W,
        "pseudo_count": int(pseudo.sum()), "unlabeled_count": int((~train_mask).sum()),
        "final_train_acc": train_acc, "final_loss": float(loss.item()),
    }, indent=2), encoding="utf-8")
    print("saved:", out_dir / "gcn_model.pth")


if __name__ == "__main__":
    main()
