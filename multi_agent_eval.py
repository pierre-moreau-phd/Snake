"""Run 4 Snake agents in parallel for the comparison video.

The 4 agents are 4 stages of the SAME DQN brain (plus a random baseline):
random  /  gen 50  /  gen 500  /  gen 7500. They each play their own game
with their own food sequence (independent randomness), greedy policy on the
trained ones. The output JSON captures one frame per tick with each agent's
state, so render_multi.py can paint them as a 2x2 split-screen.

Modes:
  tombstone — when an agent dies, its game freezes in place. The video ends
              when all 4 are dead. Most dramatic for the comparison story.
  respawn   — agents reset on death and keep playing for `--max-frames`. Use
              for longer / more equalised duration.

Usage:
    python multi_agent_eval.py --mode tombstone --seed 7
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from model import Linear_QNet
from snake_game import SnakeGameAI


AGENTS = [
    {"id": "random",  "label": "Aléatoire",      "model_path": None},
    {"id": "gen_50",  "label": "50 parties",     "model_path": "runs/main/models/gen_000050.pth"},
    {"id": "gen_500", "label": "500 parties",    "model_path": "runs/main/models/gen_000500.pth"},
    {"id": "gen_7500","label": "7 500 parties",  "model_path": "runs/main/models/gen_007500.pth"},
]


def load_model(path, hidden_size=256):
    model = Linear_QNet(11, hidden_size, 3)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def act(model, state):
    if model is None:
        a = [0, 0, 0]
        a[random.randint(0, 2)] = 1
        return a
    with torch.no_grad():
        s = torch.tensor(state, dtype=torch.float)
        out = model(s)
    a = [0, 0, 0]
    a[int(torch.argmax(out).item())] = 1
    return a


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["tombstone", "respawn"], default="tombstone")
    parser.add_argument("--max-frames", type=int, default=3000)
    parser.add_argument("--output", type=str, default="runs/main/multi_agent.json")
    parser.add_argument("--game-width", type=int, default=560)
    parser.add_argument("--game-height", type=int, default=560)
    parser.add_argument("--block-size", type=int, default=20)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    agents = []
    for cfg in AGENTS:
        model = load_model(cfg["model_path"]) if cfg["model_path"] else None
        game = SnakeGameAI(
            w=args.game_width, h=args.game_height,
            block_size=args.block_size, headless=True,
        )
        agents.append({
            "cfg": cfg, "game": game, "model": model,
            "alive": True, "final_score": 0, "death_frame": None,
        })

    frames = []
    for fi in range(args.max_frames):
        record = {"agents": []}
        any_alive = False

        for a in agents:
            game = a["game"]
            if not a["alive"]:
                record["agents"].append({
                    "snake": [list(p) for p in game.snake],
                    "food": list(game.food),
                    "direction": game.direction.name,
                    "score": a["final_score"],
                    "action": [1, 0, 0],
                    "alive": False,
                })
                continue

            any_alive = True
            state = game.get_state()
            action = act(a["model"], state)
            reward, done, score = game.play_step(action)

            record["agents"].append({
                "snake": [list(p) for p in game.snake],
                "food": list(game.food),
                "direction": game.direction.name,
                "score": int(game.score),
                "action": action,
                "alive": not done,
            })

            if done:
                a["alive"] = False
                a["final_score"] = int(score)
                a["death_frame"] = fi
                if args.mode == "respawn":
                    game.reset()
                    a["alive"] = True

        frames.append(record)
        if not any_alive and args.mode == "tombstone":
            break

    # Survivors keep playing right up to max_frames; capture their live score.
    for a in agents:
        if a["alive"]:
            a["final_score"] = int(a["game"].score)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "mode": args.mode,
        "config": {
            "w": args.game_width, "h": args.game_height,
            "block_size": args.block_size,
        },
        "agents": [{"id": a["cfg"]["id"], "label": a["cfg"]["label"]} for a in agents],
        "frames": frames,
        "stats": [
            {"id": a["cfg"]["id"],
             "final_score": a["final_score"],
             "death_frame": a["death_frame"]}
            for a in agents
        ],
    }
    with out.open("w") as fp:
        json.dump(payload, fp)

    print(f"✓ {out}")
    print(f"  frames: {len(frames)}")
    for s in payload["stats"]:
        df = s["death_frame"]
        print(f"  {s['id']:10s}  score={s['final_score']:3d}  died_at={df}")


if __name__ == "__main__":
    main()
