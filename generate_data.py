"""Génère les données d'imitation depuis le solveur PARFAIT, pour une VUE donnée
(basic = 11 bits, rich = +position absolue), et mesure le PLAFOND du BC pour cette vue.

Usage : python generate_data.py [basic|rich]
"""
import os
import sys
import random
import numpy as np
from collections import defaultdict, Counter
from snake_game import SnakeGameAI
from solver import make_solver
from views import VIEWS

HERE = os.path.dirname(os.path.abspath(__file__))
N = 150_000
SCORE_CAP = 120


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "basic"
    view, _dim = VIEWS[mode]
    out = f"{HERE}/runs/imitation_data_{mode}.npz"
    random.seed(0)
    cols = rows = 28
    block = 20
    game = SnakeGameAI(w=cols * block, h=rows * block, block_size=block,
                       headless=True, timeout_factor=100_000)
    policy, _ = make_solver(cols, rows, block)
    X, Y = [], []
    while len(X) < N:
        a = policy(game)                       # action du maître (one-hot)
        X.append(view(game, cols, rows, block))
        Y.append(int(np.argmax(a)))
        _, done, _ = game.play_step(a)
        if done or game.score >= SCORE_CAP:
            game.reset()
    X = np.asarray(X, dtype=np.float32)
    Y = np.asarray(Y, dtype=np.int64)
    os.makedirs(f"{HERE}/runs", exist_ok=True)
    np.savez(out, X=X, Y=Y)

    d = defaultdict(Counter)
    for s, y in zip((tuple(np.round(v, 4)) for v in X), Y.tolist()):
        d[s][y] += 1
    n_states = len(d)
    n_amb = sum(1 for c in d.values() if len(c) > 1)
    amb_tr = sum(sum(c.values()) for c in d.values() if len(c) > 1)
    ceiling = sum(c.most_common(1)[0][1] for c in d.values()) / len(X)
    print(f"[{mode}] {len(X)} transitions · {n_states} vues distinctes · "
          f"ambiguës {n_amb} ({100*amb_tr/len(X):.1f}% des situations vécues) · "
          f"PLAFOND BC = {100*ceiling:.1f}%")


if __name__ == "__main__":
    main()
