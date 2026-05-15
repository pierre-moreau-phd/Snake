"""Episode recording format for Snake AI replay.

An Episode captures a full game played by a snapshot of the agent — every
frame contains the game state plus the network's q-values and hidden-layer
activations at that step. Episodes are serialized to JSON so they can be
re-rendered in HQ at any time without re-running training.
"""

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional


EPISODE_FORMAT_VERSION = 1


@dataclass
class Frame:
    snake: list           # [[x, y], ...] in game-space pixels
    direction: str        # "UP" | "DOWN" | "LEFT" | "RIGHT"
    food: list            # [x, y]
    score: int
    action: list          # one-hot [straight, right, left]
    q_values: list        # raw Q outputs [q_straight, q_right, q_left]
    state: list           # 11 binary network inputs
    activations: list     # hidden-layer activations (post-ReLU)
    event: Optional[str] = None  # "ate_food", "death", "record", or None


@dataclass
class EpisodeMetadata:
    generation: int
    final_score: int
    duration_frames: int
    record_so_far: int
    timestamp: str
    agent_config: dict


@dataclass
class Episode:
    config: dict = field(default_factory=dict)
    metadata: Optional[EpisodeMetadata] = None
    frames: list = field(default_factory=list)
    version: int = EPISODE_FORMAT_VERSION


def save_episode(episode: Episode, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": episode.version,
        "config": episode.config,
        "metadata": asdict(episode.metadata) if episode.metadata else None,
        "frames": [asdict(f) for f in episode.frames],
    }
    with path.open("w") as fp:
        json.dump(payload, fp)


def load_episode(path) -> Episode:
    with Path(path).open() as fp:
        data = json.load(fp)
    if data["version"] != EPISODE_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported episode version: {data['version']} (expected {EPISODE_FORMAT_VERSION})"
        )
    metadata = EpisodeMetadata(**data["metadata"]) if data["metadata"] else None
    frames = [Frame(**f) for f in data["frames"]]
    return Episode(
        version=data["version"],
        config=data["config"],
        metadata=metadata,
        frames=frames,
    )
