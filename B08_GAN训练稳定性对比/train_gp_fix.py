"""B08：Gradient Penalty 分支使用 weight=0.1 重训（可选）。"""
import argparse
import torch
import dataset
import student

ap = argparse.ArgumentParser()
ap.add_argument('--epochs', type=int, default=50)
ap.add_argument('--lr', type=float, default=2e-4)
ap.add_argument('--weight', type=float, default=0.1)
ap.add_argument('--threads', type=int, default=8)
args = ap.parse_args()
torch.set_num_threads(args.threads)
train = dataset.load_benchmark(60000, 42)
loader = student.build_loader(train['images'], 128, 42)
G, D, g_loss, d_loss, d_cls_loss = student.train_gan(
    'Gradient Penalty', loader, epochs=args.epochs, lr=args.lr,
    device=torch.device('cpu'), seed=42, grad_penalty_weight=args.weight)
import pathlib
out = pathlib.Path('results')
out.mkdir(exist_ok=True)
torch.save(G.state_dict(), out / 'Gradient Penalty_generator.pth')
torch.save(D.state_dict(), out / 'Gradient Penalty_discriminator.pth')
print('saved Gradient Penalty models to', out)
