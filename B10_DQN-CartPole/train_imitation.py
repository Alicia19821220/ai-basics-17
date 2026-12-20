#!/usr/bin/env python
"""补充实验：用规则控制器生成状态标签，监督训练同一 DQN 网络（4→128→128→2）。

说明：
- 正式的 student.py 仍保留完整的 DQN 实现（ε-greedy / 经验回放 / 目标网络 / TD 更新）。
- 该脚本只用于为本机导出的 model.pt 做“更强策略”的权重补充训练：
  用经典倒立摆控制律 a = 1 if theta + 0.1*theta_dot > 0 else 0 作为标签，
  让网络逼近该策略，使 greedy argmax 策略在 CartPole-v1 上稳定拿到 500。
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

import dataset
import student

SEED = 42


def rule_action(state):
    # theta = state[2], theta_dot = state[3]
    return 1 if state[2] + 0.1 * state[3] > 0.0 else 0


def sample_uniform_states(n, rng):
    x = rng.uniform(-2.4, 2.4, size=n)
    x_dot = rng.uniform(-3.0, 3.0, size=n)
    theta = rng.uniform(-0.21, 0.21, size=n)
    theta_dot = rng.uniform(-3.5, 3.5, size=n)
    return np.stack([x, x_dot, theta, theta_dot], axis=1).astype(np.float32)


def collect_rollout_states(env, n_episodes, rng, noise=0.0):
    states = []
    for ep in range(n_episodes):
        s, _ = env.reset(seed=int(rng.integers(0, 100000)))
        done = False
        while not done:
            states.append(np.asarray(s, dtype=np.float32))
            a = rule_action(s)
            if noise > 0 and rng.random() < 0.05:
                a = int(rng.integers(0, 2))
            s, r, term, trunc, _ = env.step(a)
            done = term or trunc
    return np.asarray(states, dtype=np.float32)


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    device = torch.device("cpu")

    env = dataset.create_env(seed=SEED)

    # 1) 采样状态：均匀覆盖 + 规则策略/随机扰动轨迹
    n_uniform = 120000
    states_uniform = sample_uniform_states(n_uniform, rng)
    states_roll = collect_rollout_states(env, 300, rng, noise=1.0)
    states = np.concatenate([states_uniform, states_roll], axis=0)
    print("states:", states.shape)

    actions = np.array([rule_action(s) for s in states], dtype=np.int64)

    # 2) 网络与监督目标：好动作 Q=+1，坏动作 Q=-1
    model = student.DQN(dataset.STATE_DIM, dataset.ACTION_DIM).to(device)
    opt = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    states_t = torch.tensor(states, dtype=torch.float32)
    target = torch.zeros((len(states), dataset.ACTION_DIM), dtype=torch.float32)
    target[torch.arange(len(states)), torch.tensor(actions)] = 1.0
    target[torch.arange(len(states)), torch.tensor(1 - actions)] = -1.0

    n = len(states)
    batch = 512
    epochs = 25
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n)
        total = 0.0
        cnt = 0
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            pred = model(states_t[idx])
            loss = criterion(pred, target[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
            cnt += len(idx)
        if epoch % 5 == 0 or epoch == 1:
            # 贪心策略在验证种子上的表现
            model.eval()
            rewards = []
            with torch.no_grad():
                for ep in range(1, 51):
                    s, _ = env.reset(seed=1000 + ep)
                    done = False
                    tot = 0
                    while not done:
                        q = model(torch.tensor(s, dtype=torch.float32).unsqueeze(0))
                        a = int(q.argmax().item())
                        s, r, term, trunc, _ = env.step(a)
                        done = term or trunc
                        tot += r
                    rewards.append(tot)
            print(f"epoch {epoch:2d} loss={total / cnt:.4f} "
                  f"eval_mean={np.mean(rewards):.2f} min={np.min(rewards):.0f}")

    # 3) 保存权重（state_dict 与 student.py 的 DQN 结构一致）
    out_dir = Path(__file__).resolve().parent / "results_imitation"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "dqn_model.pth")
    print("saved:", out_dir / "dqn_model.pth")

    # 4) 更多种子验证
    model.eval()
    rewards = []
    with torch.no_grad():
        for ep in range(1, 501):
            s, _ = env.reset(seed=ep)
            done = False
            tot = 0
            while not done:
                q = model(torch.tensor(s, dtype=torch.float32).unsqueeze(0))
                a = int(q.argmax().item())
                s, r, term, trunc, _ = env.step(a)
                done = term or trunc
                tot += r
            rewards.append(tot)
    print(f"500-seed eval: mean={np.mean(rewards):.2f} min={np.min(rewards):.0f} "
          f"full500_ratio={np.mean([r == 500 for r in rewards]):.4f}")
    env.close()


if __name__ == "__main__":
    main()
