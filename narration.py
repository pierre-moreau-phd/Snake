"""Build the narration audio + timeline.json for the Snake video.

For each segment of the script, generates a WAV with the chosen voice via
XTTS-v2 (FR and EN). Measures the actual audio duration, then writes
timeline.json — the manifest consumed by the final video assembler.

Scores referenced in the script come from runs/main eval episodes:
- gen 50: score 36
- gen 250: score 58
- training record (over all 10000 gens): 96

Run with:
    COQUI_TOS_AGREED=1 python3 narration.py
"""

import json
import wave
from pathlib import Path

import torch

import transformers.pytorch_utils as _pu
if not hasattr(_pu, "isin_mps_friendly"):
    _pu.isin_mps_friendly = torch.isin

from TTS.api import TTS


VOICE_FR = "Damien Black"
VOICE_EN = "Damien Black"


SEGMENTS = [
    {
        "id": "intro",
        "fr": "Cette intelligence artificielle n'a jamais vu un jeu de Snake. Regardez ce qui se passe.",
        "en": "This artificial intelligence has never seen Snake before. Watch what happens.",
        "clip_episode": "gen_000001.json",
        "clip_speed": 1.0,
    },
    {
        "id": "early_death",
        "fr": "Au début, elle ne sait rien. Elle meurt en quelques secondes.",
        "en": "At first, it knows nothing. It dies within seconds.",
        "clip_episode": "gen_000005.json",
        "clip_speed": 1.5,
    },
    {
        "id": "breakthrough_50",
        "fr": "Mais après cinquante parties, quelque chose change. Score : trente-six.",
        "en": "But after fifty games, something shifts. Score: thirty-six.",
        "clip_episode": "gen_000050.json",
        "clip_speed": 2.0,
    },
    {
        "id": "learning_curve",
        "fr": "Elle apprend à anticiper. Deux cent cinquante parties : score cinquante-huit. Cinq cents : quarante-cinq.",
        "en": "It learns to anticipate. Two hundred fifty games: score fifty-eight. Five hundred: forty-five.",
        "clip_episode": "gen_000250.json",
        "clip_speed": 1.5,
    },
    {
        "id": "climax",
        "fr": "Dix mille parties plus tard, son record est quatre-vingt-seize. Et son cerveau fonctionne en temps réel.",
        "en": "Ten thousand games later, its record is ninety-six. And its brain works in real time.",
        "clip_episode": "gen_010000.json",
        "clip_speed": 1.0,
    },
    {
        "id": "outro",
        "fr": "Une intelligence artificielle qui a tout appris seule. En quelques heures.",
        "en": "An artificial intelligence that learned everything on its own. In a few hours.",
        "clip_episode": "gen_010000.json",
        "clip_speed": 1.0,
    },
]


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / float(w.getframerate())


def main():
    audio_dir = Path("runs/narration")
    audio_dir.mkdir(parents=True, exist_ok=True)

    print("Loading XTTS-v2...")
    tts = TTS(
        "tts_models/multilingual/multi-dataset/xtts_v2",
        progress_bar=False,
        gpu=False,
    )

    for lang in ("fr", "en"):
        voice = VOICE_FR if lang == "fr" else VOICE_EN
        timeline = {
            "language": lang,
            "voice": voice,
            "fps": 30,
            "canvas": {"w": 1080, "h": 1920},
            "segments": [],
        }
        cursor = 0.0

        for seg in SEGMENTS:
            audio_path = audio_dir / f"{seg['id']}_{lang}.wav"
            if not audio_path.exists():
                print(f"  → {audio_path}")
                tts.tts_to_file(
                    text=seg[lang],
                    speaker=voice,
                    language=lang,
                    file_path=str(audio_path),
                )
            else:
                print(f"  skip {audio_path}")

            dur = wav_duration(audio_path)
            timeline["segments"].append({
                "id": seg["id"],
                "text": seg[lang],
                "audio_path": str(audio_path.relative_to(Path("."))),
                "audio_duration": round(dur, 3),
                "start_time": round(cursor, 3),
                "end_time": round(cursor + dur, 3),
                "clip": {
                    "episode": f"runs/main/episodes/{seg['clip_episode']}",
                    "speed": seg["clip_speed"],
                },
            })
            cursor += dur

        timeline["total_duration"] = round(cursor, 3)
        out_path = Path(f"runs/timeline_{lang}.json")
        with out_path.open("w") as fp:
            json.dump(timeline, fp, indent=2, ensure_ascii=False)
        print(f"  ✓ {out_path} — total {cursor:.1f}s")


if __name__ == "__main__":
    main()
