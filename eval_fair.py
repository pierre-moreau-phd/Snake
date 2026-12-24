"""Comparatif JUSTE : même règle pour tous (timeout relâché = vrai Snake), cap de
pas par partie (l'algo parfait est lent → on borne la simu). On reporte le score
moyen ET la cause de fin (collision / cap de pas / grille remplie).

Politiques : Solveur PARFAIT · RL/DQN existant · Imitation 11 bits · Imitation +position.
"""
import os
from collections import Counter
import random
import numpy as np
import torch
from snake_game import SnakeGameAI
from model import Linear_QNet
from solver import make_solver
from views import VIEWS

HERE = os.path.dirname(os.path.abspath(__file__))
COLS = ROWS = 28
BLOCK = 20
GAMES = 5
STEP_CAP = 40_000
TF = 100_000       # timeout anti-boucle relâché = vrai Snake (pas de punition pour lenteur)


def run(step_fn, seed=1234):
    random.seed(seed)
    rows = []
    for _ in range(GAMES):
        g = SnakeGameAI(w=COLS * BLOCK, h=ROWS * BLOCK, block_size=BLOCK, headless=True, timeout_factor=TF)
        done = False
        steps = 0
        while not done and steps < STEP_CAP and g.score < COLS * ROWS - 3:
            done = step_fn(g)
            steps += 1
        cause = "remplit" if g.score >= COLS * ROWS - 3 else ("collision" if done else "cap_pas(vivant)")
        rows.append((g.score, cause))
    sc = [r[0] for r in rows]
    return float(np.mean(sc)), max(sc), dict(Counter(r[1] for r in rows))


def net_step(net, view):
    def f(g):
        a = int(net(torch.tensor(view(g, COLS, ROWS, BLOCK), dtype=torch.float32)).argmax())
        oh = [0, 0, 0]
        oh[a] = 1
        _, done, _ = g.play_step(oh)
        return done
    return f


def load(path, dim):
    net = Linear_QNet(dim, 256, 3)
    net.load_state_dict(torch.load(path, map_location="cpu"))
    net.eval()
    return net


def main():
    basic_v, rich_v = VIEWS["basic"][0], VIEWS["rich"][0]
    pol, _ = make_solver(COLS, ROWS, BLOCK)

    def master_step(g):
        _, done, _ = g.play_step(pol(g))
        return done

    dqn = load(f"{HERE}/runs/main/models/gen_010000.pth", 11)
    bcb = load(f"{HERE}/runs/bc_basic.pth", 11)
    bcr = load(f"{HERE}/runs/bc_rich.pth", 13)

    print(f"=== COMPARATIF JUSTE  (vrai Snake : timeout relâché · cap {STEP_CAP} pas · {GAMES} parties) ===")
    print(f"{'politique':32s} {'moy':>6s} {'max':>5s}  causes de fin")
    with torch.no_grad():
        for name, fn in [("Solveur PARFAIT (hamiltonien)", master_step),
                         ("RL / DQN existant (11 bits)", net_step(dqn, basic_v)),
                         ("Imitation 11 bits (aveugle)", net_step(bcb, basic_v)),
                         ("Imitation +position (voit)", net_step(bcr, rich_v))]:
            m, mx, causes = run(fn)
            print(f"{name:32s} {m:6.1f} {mx:5.0f}  {causes}")
    print("(cap_pas = encore VIVANT à la fin, aurait continué · l'algo parfait remplit à terme = 781)")


if __name__ == "__main__":
    main()
