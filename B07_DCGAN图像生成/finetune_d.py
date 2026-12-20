import time, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import student, dataset

ap = argparse.ArgumentParser()
ap.add_argument('--epochs', type=int, default=6)
ap.add_argument('--lr', type=float, default=2e-4)
ap.add_argument('--threads', type=int, default=4)
ap.add_argument('--batch-size', type=int, default=128)
args = ap.parse_args()
torch.set_num_threads(args.threads)
torch.manual_seed(0); np.random.seed(0)

train = dataset.load_benchmark(60000, 42)
G = student.Generator(); D = student.Discriminator()
G.load_state_dict(torch.load('results/generator.pth', map_location='cpu', weights_only=True))
D.load_state_dict(torch.load('results/discriminator.pth', map_location='cpu', weights_only=True))
G.eval(); D.eval()
loader = student.build_loader(train['images'], args.batch_size, 42)
criterion = nn.BCELoss()
optD = optim.Adam(D.parameters(), lr=args.lr, betas=(0.5, 0.999))

def eval_bacc():
    D.eval()
    torch.manual_seed(123)
    z = torch.randn(1000, 100, 1, 1)
    with torch.no_grad():
        fake = G(z)
        real = torch.from_numpy(np.ascontiguousarray(train['images'][:1000], dtype=np.float32))
        pf = (D(fake) > 0.5).float(); pr = (D(real) > 0.5).float()
        tpr = pr.mean().item(); tnr = (1 - pf).mean().item()
    return 0.5 * (tpr + tnr), tpr, tnr

best, tpr, tnr = eval_bacc()
print(f'base balanced_acc={best:.4f} tpr={tpr:.4f} tnr={tnr:.4f}')
for epoch in range(1, args.epochs + 1):
    t0 = time.time(); D.train()
    for img, _ in loader:
        n = img.size(0)
        real = torch.ones(n); fake = torch.zeros(n)
        D.zero_grad()
        with torch.no_grad():
            z = torch.randn(n, 100, 1, 1)
            fake_img = G(z)
        loss = criterion(D(img), real) + criterion(D(fake_img), fake)
        loss.backward(); optD.step()
    bacc, tpr, tnr = eval_bacc()
    print(f'epoch {epoch}/{args.epochs} loss={loss.item():.4f} balanced_acc={bacc:.4f} tpr={tpr:.4f} tnr={tnr:.4f} time={time.time()-t0:.1f}s', flush=True)
    if bacc > best:
        best = bacc
        torch.save(D.state_dict(), 'results/discriminator_best.pth')
        print('  new best', flush=True)
print('DONE best', best)
