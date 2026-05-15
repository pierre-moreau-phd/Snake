"""Assemble the final Snake video from a timeline.json.

For each segment in the timeline:
- Render frames from the linked episode, time-stretched/compressed to match
  the segment's audio_duration exactly. Events (ate_food, death) are still
  triggered even when fast-forwarding — particles + shake accumulate as
  expected.
- Captions: each segment's text is split by sentence punctuation; pygame
  draws the active sentence near the bottom of the frame, sized to fit.
- Encode the frames + narration audio as a sub-MP4.
Finally:
- Concatenate all sub-MP4s into one final MP4 (1080×1920 vertical TikTok).

SFX / BG music are then layered on top by polish_video.py.

Usage:
    python3 build_video.py runs/timeline_fr.json -o video_fr.mp4
    python3 build_video.py runs/timeline_en.json --theme retro_arcade -o video_en.mp4
    python3 build_video.py runs/timeline_fr.json --no-captions
"""

import argparse
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pygame

from episode import load_episode
from themes import get_theme
from render_episode import (
    CANVAS_W, CANVAS_H, ParticleSystem, ShakeState,
    _build_scanline_layer, render_frame,
)


# ── Captions ────────────────────────────────────────────────────────────────
def _split_sentences(text: str):
    parts = re.split(r"([.!?:])", text)
    out, buf = [], ""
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


def build_segment_captions(seg, fps):
    """Returns list of (start_local_frame, end_local_frame, text) within the
    segment. Local = relative to segment start."""
    seg_dur = seg["end_time"] - seg["start_time"]
    target_n = max(1, int(round(seg["audio_duration"] * fps)))
    sentences = _split_sentences(seg["text"])
    total_chars = sum(len(s) for s in sentences) or 1
    cursor = 0.0
    out = []
    for sent in sentences:
        share = len(sent) / total_chars
        dur = seg_dur * share
        start_f = int(cursor * fps)
        end_f = int((cursor + dur) * fps)
        out.append((start_f, end_f, sent))
        cursor += dur
    out[-1] = (out[-1][0], target_n, out[-1][2])  # snap last to segment end
    return out


def _active_caption(captions, frame_idx):
    for s, e, txt in captions:
        if s <= frame_idx < e:
            return txt
    return None


def _wrap_text(text, font, max_width):
    """Greedy line break by word so each line fits max_width."""
    words = text.split()
    lines, cur = [], ""
    for w in words:
        candidate = (cur + " " + w).strip()
        if font.size(candidate)[0] <= max_width:
            cur = candidate
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def draw_caption(surface, text, fonts, theme):
    """Renders the caption near the bottom of the canvas, wrapped + outlined."""
    if not text:
        return
    f = fonts["caption"]
    max_w = CANVAS_W - 80
    lines = _wrap_text(text, f, max_w)

    pad = 18
    line_h = f.get_linesize()
    total_h = line_h * len(lines) + pad
    base_y = CANVAS_H - 90 - total_h
    fg = theme["score_text"]
    outline = (0, 0, 0)

    for i, line in enumerate(lines):
        # Outline by blitting 4 offsets in black, then the fg on top
        ls = f.render(line, True, fg)
        os_ = f.render(line, True, outline)
        rect = ls.get_rect(center=(CANVAS_W // 2, base_y + line_h * i + line_h // 2))
        for dx in (-2, 2):
            for dy in (-2, 2):
                surface.blit(os_, rect.move(dx, dy))
        surface.blit(ls, rect)


def _ensure_ffmpeg():
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg introuvable. `brew install ffmpeg`.")


def render_segment_frames(episode, audio_duration, fps, theme, fonts,
                          scanline_layer, tmp_dir, name, captions=None):
    """Render one segment's PNGs into tmp_dir, name-prefixed.

    `captions` (optional) is a list of (start_frame, end_frame, text) within
    this segment, produced by build_segment_captions.
    Returns the number of output frames written.
    """
    src_frames = episode.frames
    n_src = len(src_frames)
    target_n = max(1, int(round(audio_duration * fps)))
    speed = n_src / target_n  # source frames per output frame

    cfg = episode.config
    play_scale = min((CANVAS_W - 80) / cfg["w"], 1000 / cfg["h"])
    play_x = (CANVAS_W - int(cfg["w"] * play_scale)) // 2
    play_y = 280
    block_px = max(1, int(cfg["block_size"] * play_scale))

    work_surf = pygame.Surface((CANVAS_W, CANVAS_H))
    final_surf = pygame.Surface((CANVAS_W, CANVAS_H))

    particles = ParticleSystem()
    shake = ShakeState()
    frames_so_far = []
    last_src = -1

    for out_i in range(target_n):
        target_src = min(int(out_i * speed), n_src - 1)

        # Process all source frames we'd skip over so events accumulate
        while last_src < target_src:
            last_src += 1
            f = src_frames[last_src]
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

        frame = src_frames[target_src]
        render_frame(work_surf, frame, episode, frames_so_far, target_src,
                     fonts, theme, scanline_layer=None)
        particles.update()
        particles.draw(work_surf)

        dx, dy = shake.offset()
        shake.step()
        final_surf.fill(theme["bg"])
        final_surf.blit(work_surf, (dx, dy))
        if scanline_layer is not None:
            final_surf.blit(scanline_layer, (0, 0))

        # Caption is drawn after everything (including scanlines) so it stays
        # crisp and unmodified by the CRT overlay.
        if captions:
            txt = _active_caption(captions, out_i)
            if txt:
                draw_caption(final_surf, txt, fonts, theme)

        pygame.image.save(final_surf, str(tmp_dir / f"{name}_{out_i:06d}.png"))

    return target_n


def encode_segment(tmp_dir, name, n_frames, audio_path, fps, out_path):
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-framerate", str(fps),
        "-i", str(tmp_dir / f"{name}_%06d.png"),
        "-i", str(audio_path),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest",
        str(out_path),
    ]
    subprocess.run(cmd, check=True)


def concat_segments(segment_paths, out_path):
    list_file = out_path.parent / "concat.txt"
    with list_file.open("w") as fp:
        for p in segment_paths:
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
    parser.add_argument("--keep-segments", action="store_true",
                        help="Don't delete per-segment MP4s after concat.")
    parser.add_argument("--no-captions", action="store_true",
                        help="Skip drawing the sentence-level captions.")
    args = parser.parse_args()

    _ensure_ffmpeg()
    timeline = json.load(open(args.timeline_path))
    lang = timeline["language"]
    out_path = Path(args.output or f"snake_{lang}_{args.theme}.mp4")

    theme = get_theme(args.theme)
    pygame.init()
    pygame.font.init()
    fonts = {
        "score": pygame.font.Font(None, 220),
        "label": pygame.font.Font(None, 56),
        "small": pygame.font.Font(None, 36),
        "tiny": pygame.font.Font(None, 28),
        "caption": pygame.font.Font(None, 72),
    }
    opts = theme.get("options")
    scanline_layer = _build_scanline_layer() if (opts and opts.scanlines) else None

    tmp_dir = Path(tempfile.mkdtemp(prefix="snake_build_"))
    segs_dir = tmp_dir / "segments"
    segs_dir.mkdir()
    print(f"→ build_video {args.timeline_path} → {out_path}  (tmp={tmp_dir})")

    segment_mp4s = []
    for seg in timeline["segments"]:
        ep_path = Path(seg["clip"]["episode"])
        episode = load_episode(ep_path)
        name = seg["id"]
        print(f"  · {name:18s}  audio={seg['audio_duration']:.2f}s  "
              f"src_frames={len(episode.frames)}")

        captions = None if args.no_captions else build_segment_captions(seg, args.fps)
        n_frames = render_segment_frames(
            episode, seg["audio_duration"], args.fps, theme, fonts,
            scanline_layer, tmp_dir, name, captions=captions)

        seg_mp4 = segs_dir / f"{name}.mp4"
        encode_segment(tmp_dir, name, n_frames, seg["audio_path"],
                       args.fps, seg_mp4)
        segment_mp4s.append(seg_mp4)

        # Free disk: drop the per-segment PNGs once encoded
        for f in tmp_dir.glob(f"{name}_*.png"):
            f.unlink()

    concat_segments(segment_mp4s, out_path)

    if args.keep_segments:
        target = out_path.parent / f"{out_path.stem}_segments"
        if target.exists():
            shutil.rmtree(target)
        shutil.move(str(segs_dir), str(target))
        print(f"  segments kept at {target}")
        shutil.rmtree(tmp_dir, ignore_errors=True)
    else:
        shutil.rmtree(tmp_dir)

    print(f"\n✓ {out_path}")


if __name__ == "__main__":
    main()
