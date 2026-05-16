"""v2 video builder — multi-clip per segment + word-pop captions + tail-silence.

Differences vs build_video.py (v1):
- Each segment has a `clips` array; clips play back-to-back at their own speeds
  (frame_start, frame_end, display_duration). Avoids the absurd 13× speed.
- After narration ends, `tail_silence` seconds of silence are appended and the
  last rendered frame is held — gives the visuals room to breathe.
- Captions are word-pop (3-5 word beats animated in) instead of sentence blocks
  (+15% engagement per 2026 TikTok caption research).

Reads runs/timeline_{lang}_v2.json (produced by narration_v2.py).

Usage:
    python3 build_video_v2.py runs/timeline_fr_v2.json -o runs/snake_fr_v2.mp4
"""

import argparse
import json
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np
import pygame
import soundfile as sf

from episode import load_episode
from themes import get_theme
from render_episode import (
    CANVAS_W, CANVAS_H, ParticleSystem, ShakeState,
    _build_scanline_layer, render_frame,
)


# ── Word-pop captions ───────────────────────────────────────────────────────
def split_word_beats(text: str, beat_size: int = 4) -> list:
    """3-5 word beats, breaking on natural punctuation when convenient."""
    # Prefer to break on commas/periods to keep natural phrasing
    import re
    words = re.findall(r"\S+", text)
    out = []
    i = 0
    while i < len(words):
        # Try to fit beat_size words; if a punctuation ends earlier, break there
        end = min(i + beat_size, len(words))
        # Look for natural break (comma/period) within the window
        for j in range(i, end):
            if words[j].endswith((",", ".", "!", "?", ":", ";")):
                end = j + 1
                break
        out.append(" ".join(words[i:end]))
        i = end
    return out


def build_segment_beats(seg, fps):
    """[(start_local_frame, end_local_frame, text)] within segment, in narration window."""
    narration_dur = seg["narration_duration"]
    beats = split_word_beats(seg["text"])
    if not beats:
        return []
    total_chars = sum(len(b) for b in beats) or 1
    cursor = 0.0
    out = []
    for b in beats:
        share = len(b) / total_chars
        dur = narration_dur * share
        start_f = int(cursor * fps)
        end_f = int((cursor + dur) * fps)
        out.append((start_f, end_f, b))
        cursor += dur
    return out


def _active_beat(beats, frame_idx):
    for s, e, txt in beats:
        if s <= frame_idx < e:
            # Pop-in: scale up over first 6 frames of the beat (0.2s @ 30fps)
            local = frame_idx - s
            scale = 1.0 if local >= 6 else 0.6 + 0.4 * (local / 6)
            return txt, scale
    return None, 1.0


def _wrap_lines(text, font, max_w):
    words = text.split()
    lines, cur = [], ""
    for w in words:
        cand = (cur + " " + w).strip()
        if font.size(cand)[0] <= max_w:
            cur = cand
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def draw_word_pop_caption(surface, text, scale, fonts, theme):
    if not text:
        return
    f = fonts["caption"]
    max_w = CANVAS_W - 120
    lines = _wrap_lines(text, f, max_w)
    line_h = f.get_linesize()
    total_h = line_h * len(lines)
    base_y = CANVAS_H - 110 - total_h

    fg = theme["score_text"]
    outline = (0, 0, 0)
    # Scale animation by rendering bigger then drawing scaled
    for i, line in enumerate(lines):
        ls = f.render(line, True, fg)
        os_ = f.render(line, True, outline)
        if scale != 1.0:
            new_w = int(ls.get_width() * scale)
            new_h = int(ls.get_height() * scale)
            ls = pygame.transform.smoothscale(ls, (new_w, new_h))
            os_ = pygame.transform.smoothscale(os_, (new_w, new_h))
        rect = ls.get_rect(center=(CANVAS_W // 2,
                                   base_y + line_h * i + line_h // 2))
        for dx in (-3, 3):
            for dy in (-3, 3):
                surface.blit(os_, rect.move(dx, dy))
        surface.blit(ls, rect)


# ── Rendering ────────────────────────────────────────────────────────────────
def _render_one_frame(work_surf, final_surf, episode, src_frame_idx,
                     frames_so_far, fonts, theme, scanline_layer,
                     particles, shake):
    """Composite a single output frame for one source frame of an episode."""
    frame = episode.frames[src_frame_idx]
    render_frame(work_surf, frame, episode, frames_so_far, src_frame_idx,
                 fonts, theme, scanline_layer=None)
    particles.update()
    particles.draw(work_surf)

    dx, dy = shake.offset()
    shake.step()
    final_surf.fill(theme["bg"])
    final_surf.blit(work_surf, (dx, dy))
    if scanline_layer is not None:
        final_surf.blit(scanline_layer, (0, 0))


def render_segment_frames(seg, fps, theme, fonts, scanline_layer,
                          tmp_dir, name):
    """Render every output frame for a segment (clips played in sequence,
    last frame held for tail_silence). Returns number of output frames."""
    beats = build_segment_beats(seg, fps)
    segment_total = max(1, int(round(seg["segment_duration"] * fps)))

    work_surf = pygame.Surface((CANVAS_W, CANVAS_H))
    final_surf = pygame.Surface((CANVAS_W, CANVAS_H))
    particles = ParticleSystem()
    shake = ShakeState()
    frames_so_far = []
    last_episode_path = None
    episode = None

    out_idx = 0
    for clip in seg["clips"]:
        ep_path = clip["episode"]
        if last_episode_path != ep_path:
            episode = load_episode(Path(ep_path))
            frames_so_far = []  # reset history per-episode (different game)
            particles = ParticleSystem()
            shake = ShakeState()
            last_episode_path = ep_path

        cfg = episode.config
        play_scale = min((CANVAS_W - 80) / cfg["w"], 1000 / cfg["h"])
        play_x = (CANVAS_W - int(cfg["w"] * play_scale)) // 2
        play_y = 280
        block_px = max(1, int(cfg["block_size"] * play_scale))

        n_src = clip["frame_end"] - clip["frame_start"]
        target_n = max(1, int(round(clip["display_duration"] * fps)))
        speed = n_src / target_n if target_n > 0 else 1.0
        last_src = clip["frame_start"] - 1

        for k in range(target_n):
            target_src = min(clip["frame_start"] + int(k * speed),
                             clip["frame_end"] - 1)
            while last_src < target_src:
                last_src += 1
                f = episode.frames[last_src]
                frames_so_far.append(f)
                if f.event == "ate_food" and f.snake:
                    hx = play_x + int(f.snake[0][0] * play_scale) + block_px // 2
                    hy = play_y + int(f.snake[0][1] * play_scale) + block_px // 2
                    particles.spawn_burst(hx, hy, theme["food"],
                                          count=30, speed=12, life=(15, 30))
                elif f.event == "death" and f.snake:
                    hx = play_x + int(f.snake[0][0] * play_scale) + block_px // 2
                    hy = play_y + int(f.snake[0][1] * play_scale) + block_px // 2
                    particles.spawn_burst(hx, hy, theme["snake_head"],
                                          count=60, speed=20, life=(25, 50))
                    particles.spawn_burst(hx, hy, theme["food"],
                                          count=20, speed=14, life=(20, 40))
                    shake.kick(28.0)

            _render_one_frame(work_surf, final_surf, episode, target_src,
                              frames_so_far, fonts, theme, scanline_layer,
                              particles, shake)
            txt, scale = _active_beat(beats, out_idx)
            if txt:
                draw_word_pop_caption(final_surf, txt, scale, fonts, theme)
            pygame.image.save(final_surf,
                              str(tmp_dir / f"{name}_{out_idx:06d}.png"))
            out_idx += 1

    # Fill the tail_silence by holding the very last rendered frame
    if out_idx > 0 and out_idx < segment_total:
        last_png = tmp_dir / f"{name}_{out_idx-1:06d}.png"
        while out_idx < segment_total:
            shutil.copyfile(last_png, tmp_dir / f"{name}_{out_idx:06d}.png")
            out_idx += 1
    return out_idx


# ── Audio: narration + tail silence ─────────────────────────────────────────
def build_segment_audio(seg, fps, out_path):
    """Concatenate the narration WAV + tail_silence and write to out_path."""
    narration_path = Path(seg["narration_audio_path"])
    audio, sr = sf.read(narration_path)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    silence_n = int(round(seg["tail_silence"] * sr))
    if silence_n > 0:
        audio = np.concatenate([audio, np.zeros(silence_n, dtype=audio.dtype)])
    sf.write(out_path, audio, sr)


def encode_segment(tmp_dir, name, audio_wav, fps, out_mp4):
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-framerate", str(fps),
        "-i", str(tmp_dir / f"{name}_%06d.png"),
        "-i", str(audio_wav),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True)


def concat_segments(seg_mp4s, out_path):
    list_file = out_path.parent / f".{out_path.stem}_concat.txt"
    with list_file.open("w") as fp:
        for p in seg_mp4s:
            fp.write(f"file '{p.absolute()}'\n")
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "concat", "-safe", "0",
        "-i", str(list_file),
        "-c", "copy",
        str(out_path),
    ]
    subprocess.run(cmd, check=True)
    list_file.unlink()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("timeline_path", type=str)
    parser.add_argument("--output", "-o", type=str, default=None)
    parser.add_argument("--theme", type=str, default="retro_arcade")
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()

    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg introuvable.")

    timeline = json.load(open(args.timeline_path))
    lang = timeline["language"]
    out_path = Path(args.output or f"snake_{lang}_v2.mp4")

    theme = get_theme(args.theme)
    pygame.init()
    pygame.font.init()
    fonts = {
        "score": pygame.font.Font(None, 220),
        "label": pygame.font.Font(None, 56),
        "small": pygame.font.Font(None, 36),
        "tiny": pygame.font.Font(None, 28),
        "caption": pygame.font.Font(None, 80),  # bigger for word-pop
    }
    opts = theme.get("options")
    scanline_layer = _build_scanline_layer() if (opts and opts.scanlines) else None

    tmp = Path(tempfile.mkdtemp(prefix="snake_v2_"))
    segs_dir = tmp / "segments"
    segs_dir.mkdir()
    print(f"→ build_video_v2 {args.timeline_path} → {out_path}")
    print(f"  target {timeline['total_duration']:.2f}s · {len(timeline['segments'])} segments")

    seg_mp4s = []
    for seg in timeline["segments"]:
        print(f"  · {seg['id']:14s}  narr={seg['narration_duration']:5.2f}s  "
              f"tail={seg['tail_silence']:4.2f}s  clips={len(seg['clips'])}")
        n_frames = render_segment_frames(
            seg, args.fps, theme, fonts, scanline_layer, tmp, seg["id"])

        audio_wav = tmp / f"{seg['id']}_audio.wav"
        build_segment_audio(seg, args.fps, audio_wav)

        seg_mp4 = segs_dir / f"{seg['id']}.mp4"
        encode_segment(tmp, seg["id"], audio_wav, args.fps, seg_mp4)
        seg_mp4s.append(seg_mp4)

        # Free disk: drop the PNGs once encoded
        for f in tmp.glob(f"{seg['id']}_*.png"):
            f.unlink()

    concat_segments(seg_mp4s, out_path)
    shutil.rmtree(tmp)
    print(f"\n✓ {out_path}")


if __name__ == "__main__":
    main()
