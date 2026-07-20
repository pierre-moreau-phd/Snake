"""Comparatif de 4 politiques HÉTÉROGÈNES en lockstep → format multi (render_multi.py, 2x2).

Politiques : algo parfait (solveur hamiltonien, sans réseau) · IA RL (DQN) ·
imitation AVEUGLE (11 bits) · imitation QUI VOIT (+position, 13 bits).
Dérivé de multi_agent_eval.py — même format de sortie, sans panneau réseau (= visuel pur, sonifiable).

Usage : python multi_hetero_eval.py [--mode tombstone|respawn] [--max-frames N] [--stride K]
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from model import Linear_QNet
from snake_game import SnakeGameAI
from solver import make_solver
from views import VIEWS

COLS = ROWS = 28

AGENTS = [
    {"id": "perfect",  "label": "Algo parfait",        "kind": "solver"},
    {"id": "rl",       "label": "IA qui apprend seule", "kind": "net", "path": "runs/main/models/gen_000050.pth", "view": "basic", "dim": 11},
    {"id": "bc_blind", "label": "IA qui copie|sans se voir", "kind": "net", "path": "runs/bc_basic.pth",         "view": "basic", "dim": 11},
    {"id": "bc_see",   "label": "IA qui copie|en se voyant", "kind": "net", "path": "runs/bc_rich.pth",          "view": "rich",  "dim": 13},
]


def load_net(path, dim):
    m = Linear_QNet(dim, 256, 3)
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    m.eval()
    return m


def make_stepper(cfg, block):
    """Retourne step(game) -> action one-hot, quel que soit le type de politique."""
    if cfg["kind"] == "solver":
        pol, _ = make_solver(COLS, ROWS, block)
        return lambda game: pol(game)
    net = load_net(cfg["path"], cfg["dim"])
    view = VIEWS[cfg["view"]][0]

    def step(game):
        with torch.no_grad():
            out = net(torch.tensor(view(game, COLS, ROWS, block), dtype=torch.float32))
        a = [0, 0, 0]
        a[int(out.argmax())] = 1
        return a
    return step


def snap(game, score, alive, action):
    return {
        "snake": [list(p) for p in game.snake],
        "food": list(game.food) if game.food else [0, 0],
        "direction": game.direction.name,
        "score": int(score),
        "action": action,
        "alive": alive,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["tombstone", "respawn"], default="tombstone")
    p.add_argument("--max-frames", type=int, default=40000)
    p.add_argument("--stride", type=int, default=15, help="stride quand les 4 jouent (fluide)")
    p.add_argument("--mid-stride", type=int, default=60, help="stride quand il reste 3 (accéléré modéré)")
    p.add_argument("--fill-stride", type=int, default=30, help="stride de DÉPART quand il reste 2 (remplissage)")
    p.add_argument("--fill-accel", type=int, default=7, help="croissance du stride par frame en phase 2 (de plus en plus vite)")
    p.add_argument("--score-cap", type=int, default=770, help="stop un agent avant la grille pleine (évite food=None)")
    p.add_argument("--output", type=str, default="runs/compare/multi_hetero.json")
    p.add_argument("--block-size", type=int, default=20)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--title", type=str, default="À quoi sert une IA ?")
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    W, H = COLS * args.block_size, ROWS * args.block_size

    agents = []
    for cfg in AGENTS:
        game = SnakeGameAI(w=W, h=H, block_size=args.block_size, headless=True, timeout_factor=100_000)
        agents.append({"cfg": cfg, "game": game, "step": make_stepper(cfg, args.block_size),
                       "alive": True, "final_score": 0, "death_frame": None})

    frames = []
    rec_idx = 0
    next_rec = 0
    fill_i = 0
    fi = 0
    for fi in range(args.max_frames):
        row = []
        any_alive = False
        for a in agents:
            game = a["game"]
            if not a["alive"]:
                row.append(snap(game, a["final_score"], False, [1, 0, 0]))
                continue
            any_alive = True
            action = a["step"](game)
            _, done, _ = game.play_step(action)
            if game.score >= args.score_cap:      # arrêt propre avant la grille pleine
                done = True
            row.append(snap(game, game.score, not done, action))
            if done:
                a["alive"] = False
                a["final_score"] = int(game.score)
                a["death_frame"] = rec_idx
                if args.mode == "respawn":
                    game.reset()
                    a["alive"] = True
        alive_n = sum(1 for a in agents if a["alive"])
        if alive_n >= 4:
            cur = args.stride
        elif alive_n == 3:
            cur = args.mid_stride
        else:                                              # ne reste que 2 : de plus en plus vite
            cur = args.fill_stride + fill_i * args.fill_accel
        if fi >= next_rec:
            frames.append({"agents": row})
            rec_idx += 1
            if alive_n <= 2:
                fill_i += 1
            next_rec = fi + cur
        if not any_alive and args.mode == "tombstone":
            break
    for a in agents:
        if a["alive"]:
            a["final_score"] = int(a["game"].score)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1, "mode": args.mode, "title": args.title,
        "config": {"w": W, "h": H, "block_size": args.block_size},
        "agents": [{"id": a["cfg"]["id"], "label": a["cfg"]["label"]} for a in agents],
        "frames": frames,
        "stats": [{"id": a["cfg"]["id"], "final_score": a["final_score"], "death_frame": a["death_frame"]} for a in agents],
    }
    with out.open("w") as fp:
        json.dump(payload, fp)
    print(f"✓ {out} · {len(frames)} frames enregistrées (sur {fi+1} ticks, stride {args.stride})")
    for s in payload["stats"]:
        print(f"  {s['id']:10s} score={s['final_score']:4d} died_frame={s['death_frame']}")


if __name__ == "__main__":
    main()
