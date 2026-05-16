"""Add procedural SFX + ambient BG music to a built video. Also writes the
captions as an SRT sidecar (for TikTok upload), since the local ffmpeg lacks
libass — captions are instead drawn directly by build_video.py via pygame.

Reads:
  - <video>.mp4 produced by build_video.py (captions already drawn)
  - timeline.json (for segment timings)
  - the episode JSONs referenced by the timeline (for event timestamps)

Produces:
  - <video>_polished.mp4 = video + (narration ⊕ SFX ⊕ drone)
  - <video>.srt sidecar in case the user wants TikTok auto-caption overlay

Usage:
    python3 polish_video.py runs/snake_fr_v2.mp4 runs/timeline_fr.json
"""

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from episode import load_episode


SR = 44100  # sample rate for procedural audio


# ── Procedural SFX ──────────────────────────────────────────────────────────
def envelope_ad(n, attack_s=0.003, decay_s=0.10):
    env = np.ones(n)
    a = max(1, int(attack_s * SR))
    d = max(1, int(decay_s * SR))
    if a < n:
        env[:a] = np.linspace(0, 1, a)
    if d < n - a:
        env[-d:] = np.linspace(1, 0, d)
    elif d >= n:
        env[:] = np.linspace(1, 0, n)
    return env


def gen_pop():
    """Bright 8-bit blip for ate_food."""
    dur = 0.12
    n = int(dur * SR)
    t = np.linspace(0, dur, n, endpoint=False)
    freq = np.linspace(880, 1760, n)
    wave = np.sign(np.sin(2 * np.pi * freq * t))  # square for 8-bit feel
    env = envelope_ad(n, attack_s=0.002, decay_s=0.10)
    return (wave * env * 0.30).astype(np.float32)


def gen_glitch():
    """Crash glitch + descending pitch for death."""
    dur = 0.55
    n = int(dur * SR)
    t = np.linspace(0, dur, n, endpoint=False)
    freq = np.linspace(220, 40, n)
    sq = np.sign(np.sin(2 * np.pi * freq * t)) * 0.5
    noise = (np.random.randn(n) * 0.4) * np.linspace(1, 0, n) ** 1.5
    env = envelope_ad(n, attack_s=0.001, decay_s=0.40)
    return ((sq + noise) * env * 0.40).astype(np.float32)


def gen_drone(duration: float):
    """Low ambient drone — 3 sine partials w/ slow LFO modulation."""
    n = int(duration * SR)
    t = np.linspace(0, duration, n, endpoint=False)
    lfo = np.sin(2 * np.pi * 0.08 * t)
    wave = (
        np.sin(2 * np.pi * (90 + lfo * 4) * t) * 0.45 +
        np.sin(2 * np.pi * (135 + lfo * 6) * t) * 0.30 +
        np.sin(2 * np.pi * (180 + lfo * 3) * t) * 0.18
    )
    hum = np.sin(2 * np.pi * 360 * t) * 0.04
    # Fade in/out
    fade = int(1.5 * SR)
    env = np.ones(n)
    env[:fade] = np.linspace(0, 1, fade)
    env[-fade:] = np.linspace(1, 0, fade)
    return ((wave + hum) * env * 0.10).astype(np.float32)


# ── Events → SFX track ──────────────────────────────────────────────────────
def collect_events(timeline):
    """Yield (global_time_seconds, event_type) for every segment+event.

    Handles both v1 (single `clip` per segment, full episode replayed) and
    v2 (multi-`clips` per segment with explicit frame ranges).
    """
    version = timeline.get("version", 1)
    for seg in timeline["segments"]:
        if version >= 2:
            cursor = seg["start_time"]
            for clip in seg["clips"]:
                ep = load_episode(Path(clip["episode"]))
                f0, f1 = clip["frame_start"], clip["frame_end"]
                src_n = f1 - f0
                if src_n <= 0:
                    continue
                disp = clip["display_duration"]
                for i in range(f0, f1):
                    f = ep.frames[i]
                    if f.event in ("ate_food", "death"):
                        t_in_clip = (i - f0) * disp / src_n
                        yield cursor + t_in_clip, f.event
                cursor += disp
        else:
            ep = load_episode(Path(seg["clip"]["episode"]))
            n_src = len(ep.frames)
            if n_src == 0:
                continue
            for i, f in enumerate(ep.frames):
                if f.event in ("ate_food", "death"):
                    t_in_seg = i * seg["audio_duration"] / n_src
                    yield seg["start_time"] + t_in_seg, f.event


def build_sfx_track(timeline) -> np.ndarray:
    total = timeline["total_duration"]
    track = np.zeros(int((total + 1.0) * SR), dtype=np.float32)  # +1s pad
    pop = gen_pop()
    glitch = gen_glitch()
    for t, kind in collect_events(timeline):
        clip = pop if kind == "ate_food" else glitch
        s = int(t * SR)
        e = min(s + len(clip), len(track))
        track[s:e] += clip[: e - s]
    return track


# ── Captions ────────────────────────────────────────────────────────────────
# Strategy: use the *exact* segment text from timeline.json (no Whisper STT
# errors), split each segment into sentences by punctuation, distribute time
# proportionally to character count. Result : accurate text + approximate
# but believable word-level pacing, fully deterministic.

import re


def srt_timestamp(seconds: float) -> str:
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def split_sentences(text: str):
    """Split a segment's text by ., !, ?, : while keeping the punctuation."""
    parts = re.split(r"([.!?:])", text)
    out = []
    buf = ""
    for p in parts:
        if not p:
            continue
        if p in ".!?:":
            buf = (buf + p).strip()
            if buf:
                out.append(buf)
            buf = ""
        else:
            buf += p
    if buf.strip():
        out.append(buf.strip())
    return out or [text.strip()]


def build_srt(timeline) -> str:
    """SRT sidecar — uses narration window only (skips tail_silence in v2)."""
    entries = []
    idx = 1
    version = timeline.get("version", 1)
    for seg in timeline["segments"]:
        seg_start = seg["start_time"]
        if version >= 2:
            window = seg["narration_duration"]
        else:
            window = seg["end_time"] - seg_start
        sentences = split_sentences(seg["text"])
        total_chars = sum(len(s) for s in sentences) or 1
        cursor = 0.0
        for sent in sentences:
            share = len(sent) / total_chars
            dur = window * share
            entries.append(
                f"{idx}\n"
                f"{srt_timestamp(seg_start + cursor)} --> "
                f"{srt_timestamp(seg_start + cursor + dur)}\n"
                f"{sent}\n"
            )
            idx += 1
            cursor += dur
    return "\n".join(entries)


# ── ffmpeg mux (2-pass: audio mix → subtitle burn) ──────────────────────────
def mux_audio(video_path, sfx_wav, music_wav, out_path,
              music_gain=0.20, sfx_gain=0.60):
    """Pass 1: mix narration + SFX + drone, no subtitles. Copies video stream."""
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(video_path),
        "-i", str(sfx_wav),
        "-i", str(music_wav),
        "-filter_complex",
        f"[1:a]volume={sfx_gain}[sfx];"
        f"[2:a]volume={music_gain}[music];"
        f"[0:a][sfx]amix=inputs=2:duration=first:dropout_transition=0[mix1];"
        f"[mix1][music]amix=inputs=2:duration=first:dropout_transition=0[aout]",
        "-map", "0:v", "-map", "[aout]",
        "-c:v", "copy",
        "-c:a", "aac", "-b:a", "192k",
        str(out_path),
    ]
    subprocess.run(cmd, check=True)


def burn_captions(video_path, srt_path, out_path, theme="retro_arcade"):
    """Pass 2: burn subtitles. Re-encodes video. Comma-escaped style.

    The libass-backed `subtitles` filter parses force_style as colon-separated
    options with commas inside; commas inside the style itself must be escaped
    with backslash so they aren't confused with the filter chain separator.
    """
    color = "&H78FFB4&" if theme == "retro_arcade" else "&Hffffff&"
    style = (
        f"FontName=Arial\\,FontSize=22\\,"
        f"PrimaryColour={color}\\,OutlineColour=&H000000&\\,"
        f"BorderStyle=1\\,Outline=2\\,Shadow=0\\,"
        f"Alignment=2\\,MarginV=70"
    )
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(video_path),
        "-vf", f"subtitles={srt_path}:force_style='{style}'",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
        "-c:a", "copy",
        str(out_path),
    ]
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video_path", type=str)
    parser.add_argument("timeline_path", type=str)
    parser.add_argument("--output", "-o", type=str, default=None)
    parser.add_argument("--music-gain", type=float, default=0.20)
    parser.add_argument("--sfx-gain", type=float, default=0.60)
    parser.add_argument("--theme", type=str, default="retro_arcade")
    args = parser.parse_args()

    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg introuvable.")

    timeline = json.load(open(args.timeline_path))
    video_path = Path(args.video_path)
    out_path = Path(args.output or
                    video_path.with_name(f"{video_path.stem}_polished.mp4"))

    tmp = Path(tempfile.mkdtemp(prefix="snake_polish_"))
    sfx_wav = tmp / "sfx.wav"
    music_wav = tmp / "music.wav"
    srt_path = tmp / "captions.srt"

    print(f"→ Building SFX track…")
    sfx_track = build_sfx_track(timeline)
    sf.write(sfx_wav, sfx_track, SR)
    n_events = sum(1 for _ in collect_events(timeline))
    print(f"  {n_events} events placed")

    print(f"→ Building ambient drone (BG)…")
    drone = gen_drone(timeline["total_duration"] + 0.5)
    sf.write(music_wav, drone, SR)

    print(f"→ Building SRT from timeline (sentence-split, char-proportional timing)…")
    srt = build_srt(timeline)
    srt_path.write_text(srt)
    print(f"  {srt.count('-->')} caption entries")

    # SRT sidecar next to the output video, for TikTok caption upload.
    srt_sidecar = out_path.with_suffix(".srt")
    srt_sidecar.write_text(srt_path.read_text())
    print(f"  SRT sidecar → {srt_sidecar}")

    print(f"→ Muxing audio (narration + SFX + drone) → {out_path}")
    mux_audio(video_path, sfx_wav, music_wav, out_path,
              music_gain=args.music_gain, sfx_gain=args.sfx_gain)

    shutil.rmtree(tmp)
    print(f"\n✓ {out_path}")


if __name__ == "__main__":
    main()
