"""v2 narration generator — 3-act structure, target 60s, multi-clip per segment.

Each segment has:
- narration text (FR + EN)
- tail_silence: extra silent seconds after the narration audio (visual keeps playing)
- clips: ordered list of (episode, frame_start, frame_end, display_duration)
  played back-to-back within the segment

A segment's total on-screen duration = narration_duration + tail_silence.
The sum of clip display_durations should equal segment_duration; the renderer
trims/extends the last clip if there's a mismatch.

Generates audio via Coqui XTTS-v2 (Damien Black) and writes timeline_{lang}_v2.json.

Usage:
    COQUI_TOS_AGREED=1 python3 narration_v2.py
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
EPISODES_DIR = "runs/main/episodes"
TARGET_TOTAL_DURATION = 60.0  # auto-extend last segment's tail to hit this


# ── 3-act script (target ~60s with breathing room) ──────────────────────────
# narration_durations are filled in after TTS; tail_silence + display_durations
# are tuned to hit 60s exactly once we know actual audio lengths.
SEGMENTS = [
    # ── Act 1 — Hook + setup ─────────────────────────────────────────────
    {
        "id": "hook",
        "fr": "Cette intelligence artificielle a joué dix mille parties au Snake. Regardez ce qu'elle a appris.",
        "en": "This artificial intelligence played Snake ten thousand times. Watch what it learned.",
        "tail_silence": 0.0,
        "clips": [
            # Trained snake under the hook (end-state B-roll, +47% retention per research)
            {"episode": "gen_010000.json", "frame_start": 0, "frame_end": 200},
        ],
    },
    {
        "id": "early_state",
        "fr": "Au début, elle ne savait rien. Elle mourait en quelques secondes.",
        "en": "At first, it knew nothing. It died within seconds.",
        "tail_silence": 0.3,
        "clips": [
            # 2 visible deaths back-to-back — gen_1 instant, gen_100 last frames die hard
            {"episode": "gen_000001.json", "frame_start": 0, "frame_end": 14},
            {"episode": "gen_000100.json", "frame_start": 150, "frame_end": 199},
        ],
    },

    # ── Act 2 — Fail montage (tight cluster, mocking captions) ───────────
    {
        "id": "fails_loop",
        "fr": "Et elle faisait des erreurs absurdes. Elle tournait en rond pendant des minutes.",
        "en": "And it made absurd mistakes. It circled for ages.",
        "tail_silence": 0.3,
        "clips": [
            # Long single take of gen_10 actually circling — 468 loop-frames detected in this ep
            {"episode": "gen_000010.json", "frame_start": 100, "frame_end": 360},
        ],
    },
    {
        "id": "fails_walls",
        # Match the actual visual: a competent snake that hugs the walls (near_wall=40% of frames)
        "fr": "Elle se collait aux murs comme un débutant.",
        "en": "It hugged the walls like a beginner.",
        "tail_silence": 0.5,
        "clips": [
            {"episode": "gen_000050.json", "frame_start": 700, "frame_end": 850},
        ],
    },
    {
        "id": "fails_self",
        "fr": "Et elle se mordait elle-même.",
        "en": "And it bit itself.",
        "tail_silence": 0.3,
        "clips": [
            {"episode": "gen_000100.json", "frame_start": 100, "frame_end": 199},
        ],
    },

    # ── Act 3 — Learning curve + climax (let it breathe) ─────────────────
    {
        "id": "breakthrough",
        "fr": "Mais après cinquante parties, quelque chose change. Elle commence à manger. Score : trente-six.",
        "en": "But after fifty games, something shifts. It starts eating. Score: thirty-six.",
        "tail_silence": 1.5,
        "clips": [
            # Late-game frames of gen_50 — snake is big (length 30+), score climbs 28→36
            # so the "score 36" claim is actually visible at the end of the clip.
            {"episode": "gen_000050.json", "frame_start": 1700, "frame_end": 2000},
        ],
    },
    {
        "id": "midskill",
        "fr": "Cinq cents parties plus tard, son cerveau anticipe, planifie, survit.",
        "en": "Five hundred games later, its brain anticipates, plans, survives.",
        "tail_silence": 2.0,
        "clips": [
            {"episode": "gen_000500.json", "frame_start": 50, "frame_end": 410},
        ],
    },
    {
        "id": "climax",
        # "Record d'entraînement" clarifies it's the training high-water mark, not the
        # current eval score (which is 17 — what the viewer actually sees).
        "fr": "Génération dix mille. Record d'entraînement : quatre-vingt-seize. Tout appris seule, en quelques heures.",
        "en": "Generation ten thousand. Training record: ninety-six. All learned alone, in a few hours.",
        "tail_silence": 1.0,
        "clips": [
            {"episode": "gen_010000.json", "frame_start": 0, "frame_end": 286},
        ],
    },

    # ── Outro — Self-bite twist + held death frame ───────────────────────
    {
        "id": "loop_tease",
        "fr": "Et après dix mille parties d'entraînement... elle se mange encore la queue.",
        "en": "And after ten thousand games of training... it still bites its own tail.",
        "tail_silence": 4.0,
        "clips": [
            # The actual self-collision death sequence of gen 10000.
            # Played slow (display_duration > natural) → held death frame absorbs the tail.
            {"episode": "gen_010000.json", "frame_start": 260, "frame_end": 286},
        ],
    },
]


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / float(w.getframerate())


def main():
    audio_dir = Path("runs/narration_v2")
    audio_dir.mkdir(parents=True, exist_ok=True)

    print("Loading XTTS-v2 (FR + EN cross-lingual)…")
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2",
              progress_bar=False, gpu=False)

    for lang in ("fr", "en"):
        voice = VOICE_FR if lang == "fr" else VOICE_EN
        timeline = {
            "version": 2,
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
                tts.tts_to_file(text=seg[lang], speaker=voice,
                                language=lang, file_path=str(audio_path))
            else:
                print(f"  skip {audio_path}")

            narration_dur = wav_duration(audio_path)
            segment_dur = narration_dur + seg["tail_silence"]

            # Frame-count totals → display duration distribution
            total_src_frames = sum(c["frame_end"] - c["frame_start"]
                                   for c in seg["clips"])
            clips_out = []
            for clip in seg["clips"]:
                src_frames = clip["frame_end"] - clip["frame_start"]
                share = src_frames / max(1, total_src_frames)
                display_dur = segment_dur * share
                speed = src_frames / max(0.01, display_dur * timeline["fps"])
                clips_out.append({
                    "episode": f"{EPISODES_DIR}/{clip['episode']}",
                    "frame_start": clip["frame_start"],
                    "frame_end": clip["frame_end"],
                    "display_duration": round(display_dur, 3),
                    "speed": round(speed, 3),
                })

            timeline["segments"].append({
                "id": seg["id"],
                "text": seg[lang],
                "narration_audio_path": str(audio_path.relative_to(Path("."))),
                "narration_duration": round(narration_dur, 3),
                "tail_silence": seg["tail_silence"],
                "segment_duration": round(segment_dur, 3),
                "start_time": round(cursor, 3),
                "end_time": round(cursor + segment_dur, 3),
                "clips": clips_out,
            })
            cursor += segment_dur

        # Auto-extend the loop_tease tail to hit exactly TARGET_TOTAL_DURATION.
        # The extra silence becomes a held last frame — perfect for a "gen 10001..."
        # text overlay before the loop.
        slack = TARGET_TOTAL_DURATION - cursor
        if slack > 0.05:
            last = timeline["segments"][-1]
            last["tail_silence"] = round(last["tail_silence"] + slack, 3)
            last["segment_duration"] = round(last["segment_duration"] + slack, 3)
            last["end_time"] = round(last["end_time"] + slack, 3)
            # Re-distribute clip display durations within the now-longer segment
            total_src = sum(c["frame_end"] - c["frame_start"] for c in last["clips"])
            for c in last["clips"]:
                src_f = c["frame_end"] - c["frame_start"]
                share = src_f / max(1, total_src)
                new_dur = last["segment_duration"] * share
                c["display_duration"] = round(new_dur, 3)
                c["speed"] = round(src_f / max(0.01, new_dur * timeline["fps"]), 3)
            cursor += slack
            print(f"  ↳ extended loop_tease by {slack:.2f}s to reach 60s")

        timeline["total_duration"] = round(cursor, 3)
        out = Path(f"runs/timeline_{lang}_v2.json")
        out.write_text(json.dumps(timeline, indent=2, ensure_ascii=False))
        print(f"  ✓ {out} — total {cursor:.2f}s")


if __name__ == "__main__":
    main()
