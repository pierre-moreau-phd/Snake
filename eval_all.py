"""Comparatif final en JEU (mêmes 50 parties, timeout normal) :
Solveur PARFAIT · RL/DQN existant · Imitation vue 11 bits · Imitation vue enrichie.
"""
import os
import random
import numpy as np
import torch
from snake_game import SnakeGameAI
from model import Linear_QNet
from views import VIEWS

HERE = os.path.dirname(os.path.abspath(__file__))
COLS = ROWS = 28
BLOCK = 20
GAMES = 50


@torch.no_grad()
def eval_net(net, view, seed=1234):
    random.seed(seed)
    sc = []
    for _ in range(GAMES):
        g = SnakeGameAI(w=COLS * BLOCK, h=ROWS * BLOCK, block_size=BLOCK, headless=True)
        done = False
        while not done:
            s = torch.tensor(view(g, COLS, ROWS, BLOCK), dtype=torch.float32)
            a = int(net(s).argmax().item())
            oh = [0, 0, 0]
            oh[a] = 1
            _, done, _ = g.play_step(oh)
        sc.append(g.score)
    return float(np.mean(sc)), max(sc), min(sc)


def load(path, dim):
    net = Linear_QNet(dim, 256, 3)
    net.load_state_dict(torch.load(path, map_location="cpu"))
    net.eval()
    return net


def main():
    basic_v = VIEWS["basic"][0]
    rich_v = VIEWS["rich"][0]
    rows = [("Solveur PARFAIT (hamiltonien)", "~781", "781", "781", "remplit, 0 mort")]
    import os
    dqn_path = f"{HERE}/runs/main/models/gen_10000.pth"
    if os.path.exists(dqn_path):
        m, mx, mn = eval_net(load(dqn_path, 11), basic_v)
        rows.append(("RL / DQN existant (11 bits)", f"{m:.1f}", str(mx), str(mn), ""))
    else:
        rows.append(("RL / DQN existant", "?", "?", "?", f"introuvable: {dqn_path}"))
    m, mx, mn = eval_net(load(f"{HERE}/runs/bc_basic.pth", 11), basic_v)
    rows.append(("Imitation — vue 11 bits (aveugle)", f"{m:.1f}", str(mx), str(mn), ""))
    m, mx, mn = eval_net(load(f"{HERE}/runs/bc_rich.pth", 13), rich_v)
    rows.append(("Imitation — vue +position (voit)", f"{m:.1f}", str(mx), str(mn), ""))

    print(f"\n=== COMPARATIF Snake ({GAMES} parties, timeout normal) ===")
    print(f"{'politique':38s} {'moy':>6s} {'max':>5s} {'min':>5s}  note")
    for name, m, mx, mn, note in rows:
        print(f"{name:38s} {m:>6s} {mx:>5s} {mn:>5s}  {note}")


if __name__ == "__main__":
    main()
