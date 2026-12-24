"""Behavior cloning du solveur parfait, pour une VUE donnée. Entraîne, mesure
l'accuracy, PUIS fait jouer l'IA — pour voir si la vue enrichie la fait rattraper.

Usage : python train_bc.py [basic|rich]
"""
import os
import sys
import random
import numpy as np
import torch
import torch.nn as nn
from snake_game import SnakeGameAI
from model import Linear_QNet
from views import VIEWS

HERE = os.path.dirname(os.path.abspath(__file__))
EPOCHS = 40
BATCH = 512
EVAL_GAMES = 50


def play_policy(net, view, cols, rows, block, n_games, seed=1234):
    random.seed(seed)
    scores = []
    for _ in range(n_games):
        g = SnakeGameAI(w=cols * block, h=rows * block, block_size=block, headless=True)  # timeout NORMAL
        done = False
        while not done:
            s = torch.tensor(view(g, cols, rows, block), dtype=torch.float32)
            a = int(net(s).argmax().item())
            oh = [0, 0, 0]
            oh[a] = 1
            _, done, _ = g.play_step(oh)
        scores.append(g.score)
    return scores


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "basic"
    view, dim = VIEWS[mode]
    torch.manual_seed(0)
    d = np.load(f"{HERE}/runs/imitation_data_{mode}.npz")
    X = torch.tensor(d["X"], dtype=torch.float32)
    Y = torch.tensor(d["Y"], dtype=torch.long)
    n = len(X)
    idx = torch.randperm(n)
    tr, va = idx[:int(.9 * n)], idx[int(.9 * n):]
    net = Linear_QNet(dim, 256, 3)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    ce = nn.CrossEntropyLoss()
    for _ in range(EPOCHS):
        net.train()
        perm = tr[torch.randperm(len(tr))]
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]
            opt.zero_grad()
            ce(net(X[b]), Y[b]).backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        acc = (net(X[va]).argmax(1) == Y[va]).float().mean().item()
    torch.save(net.state_dict(), f"{HERE}/runs/bc_{mode}.pth")
    scores = play_policy(net, view, 28, 28, 20, EVAL_GAMES)
    print(f"[{mode}] val acc = {100*acc:.1f}% · BC en JEU ({EVAL_GAMES} parties) : "
          f"moy {np.mean(scores):.1f} · max {max(scores)} · min {min(scores)}")


if __name__ == "__main__":
    main()
