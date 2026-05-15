"""Headless training driver for Snake AI.

Runs DQN training without any pygame rendering for maximum throughput. At each
milestone generation, saves a model checkpoint and records a full evaluation
episode (greedy / no exploration) as JSON. Those episodes are the input for
render_episode.py, which assembles them into TikTok-ready MP4s.

Usage:
    python train_headless.py --generations 1000
    python train_headless.py --generations 5000 --hidden-size 256 \
        --milestones 1 5 10 25 50 100 250 500 1000 2500 5000
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from agent import Agent
from snake_game import SnakeGameAI
from episode import Episode, EpisodeMetadata, Frame, save_episode


DEFAULT_MILESTONES = (1, 5, 10, 25, 50, 100, 250, 500, 1000)


def record_evaluation_episode(agent, game_cfg, generation, record_so_far) -> Episode:
    """Play one greedy episode end-to-end and capture every frame."""
    game = SnakeGameAI(**game_cfg, headless=True)
    frames = []
    done = False
    score_before = 0

    # Hard cap on eval frames so a stuck snake doesn't dominate the file.
    max_frames = 2000

    while not done and len(frames) < max_frames:
        state = agent.get_state(game)
        action, q_values, activations = agent.act_with_trace(state)
        score_before = game.score

        reward, done, score = game.play_step(action)

        if done:
            event = "death"
        elif score > score_before:
            event = "ate_food"
        else:
            event = None

        state_list = state.tolist() if hasattr(state, "tolist") else list(state)
        frames.append(Frame(
            snake=[list(p) for p in game.snake],
            direction=game.direction.name,
            food=list(game.food),
            score=int(game.score),
            action=action,
            q_values=q_values,
            state=[int(v) for v in state_list],
            activations=activations,
            event=event,
        ))

    metadata = EpisodeMetadata(
        generation=generation,
        final_score=int(game.score),
        duration_frames=len(frames),
        record_so_far=int(max(record_so_far, game.score)),
        timestamp=datetime.now().isoformat(),
        agent_config={"hidden_size": agent.model.linear1.out_features},
    )
    return Episode(config=game_cfg, metadata=metadata, frames=frames)


def main():
    parser = argparse.ArgumentParser(description="Headless Snake DQN trainer.")
    parser.add_argument("--generations", type=int, default=1000)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--milestones", type=int, nargs="*",
                        default=list(DEFAULT_MILESTONES))
    parser.add_argument("--game-width", type=int, default=560)
    parser.add_argument("--game-height", type=int, default=560)
    parser.add_argument("--block-size", type=int, default=20)
    args = parser.parse_args()

    out_dir = Path(args.output_dir or f"runs/{datetime.now():%Y%m%d-%H%M%S}")
    (out_dir / "models").mkdir(parents=True, exist_ok=True)
    (out_dir / "episodes").mkdir(parents=True, exist_ok=True)

    game_cfg = {
        "w": args.game_width,
        "h": args.game_height,
        "block_size": args.block_size,
    }

    agent = Agent(hidden_size=args.hidden_size)
    game = SnakeGameAI(**game_cfg, headless=True)

    record = 0
    scores = []
    milestones = set(args.milestones)

    print(f"→ {args.generations} générations  ·  device={agent.device}  "
          f"·  hidden={args.hidden_size}  ·  out={out_dir}")
    print(f"  milestones: {sorted(milestones)}")

    t0 = time.time()
    last_log = t0

    while agent.n_games < args.generations:
        state_old = agent.get_state(game)
        action = agent.get_action(state_old)
        reward, done, score = game.play_step(action)
        state_new = agent.get_state(game)

        agent.train_short_memory(state_old, action, reward, state_new, done)
        agent.remember(state_old, action, reward, state_new, done)

        if not done:
            continue

        game.reset()
        agent.n_games += 1
        agent.train_long_memory()

        if score > record:
            record = score
        scores.append(int(score))

        now = time.time()
        if now - last_log > 5:
            recent = scores[-50:]
            gps = agent.n_games / (now - t0)
            print(f"  gen {agent.n_games:5d}  ·  record {record:3d}  "
                  f"·  avg50 {sum(recent)/max(1,len(recent)):5.1f}  "
                  f"·  {gps:6.1f} gen/s")
            last_log = now

        if agent.n_games in milestones:
            model_path = out_dir / "models" / f"gen_{agent.n_games:06d}.pth"
            agent.model.save(str(model_path))

            episode = record_evaluation_episode(
                agent, game_cfg, agent.n_games, record)
            ep_path = out_dir / "episodes" / f"gen_{agent.n_games:06d}.json"
            save_episode(episode, ep_path)

            print(f"  ✓ milestone gen {agent.n_games}  "
                  f"·  eval score={episode.metadata.final_score}  "
                  f"·  frames={episode.metadata.duration_frames}")

    with (out_dir / "training_log.json").open("w") as fp:
        json.dump({
            "scores_per_generation": scores,
            "final_record": record,
            "total_generations": agent.n_games,
            "hidden_size": args.hidden_size,
            "duration_seconds": time.time() - t0,
            "milestones": sorted(milestones),
        }, fp)

    print(f"\nDone in {time.time()-t0:.1f}s  ·  record {record}  ·  {out_dir}")


if __name__ == "__main__":
    main()
