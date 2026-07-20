"""Render the multi-agent JSON to a 2x2 split-screen MP4.

4 agents (random / gen 50 / gen 500 / gen 7500) play in parallel; each gets
a quadrant. When an agent dies, its quadrant dims and shows a tombstone with
its final score. The video ends when all 4 are dead (tombstone mode).

Theme is loaded from themes.py — same retro_arcade aesthetic as the single
agent renderer.

Usage:
    python render_multi.py runs/main/multi_agent.json -o runs/multi.mp4
"""

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import pygame

from themes import get_theme


CANVAS_W = 1080
CANVAS_H = 1920
FPS = 30


# Layout: top header band + 2x2 grid below
HEADER_H = 140


def _ensure_ffmpeg():
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg introuvable. `brew install ffmpeg`.")


def _build_scanline_layer():
    layer = pygame.Surface((CANVAS_W, CANVAS_H), pygame.SRCALPHA)
    for y in range(0, CANVAS_H, 4):
        pygame.draw.line(layer, (0, 0, 0, 70), (0, y), (CANVAS_W, y))
    return layer


def draw_quadrant(surface, frame_agent, cell_rect, label, theme, fonts, is_dead, final_score):
    """One agent's game rendered inside `cell_rect`."""
    cell_bg = theme["play_bg"] if not is_dead else theme["bg"]
    pygame.draw.rect(surface, cell_bg, cell_rect)
    pygame.draw.rect(surface, theme["play_border"], cell_rect, 2)

    # Label band
    label_band = pygame.Rect(cell_rect.left, cell_rect.top, cell_rect.width, 60)
    pygame.draw.rect(surface, theme["bg"], label_band)
    lines = label.split("|")
    if len(lines) > 1:                                  # label sur 2 lignes (police réduite)
        lf = fonts.get("label_small", fonts["label"])
        surfs = [lf.render(s, True, theme["gen_text"]) for s in lines]
        total_h = sum(s.get_height() for s in surfs)
        y = label_band.centery - total_h // 2
        for s in surfs:
            surface.blit(s, s.get_rect(centerx=label_band.centerx, top=y))
            y += s.get_height()
    else:
        lbl_surf = fonts["label"].render(label, True, theme["gen_text"])
        surface.blit(lbl_surf, lbl_surf.get_rect(center=label_band.center))

    # Game area = square below the label band
    game_top = label_band.bottom + 8
    game_size = min(cell_rect.width - 16, cell_rect.bottom - 80 - game_top)
    game_rect = pygame.Rect(
        cell_rect.left + (cell_rect.width - game_size) // 2,
        game_top,
        game_size,
        game_size,
    )
    pygame.draw.rect(surface, theme["bg"], game_rect)
    pygame.draw.rect(surface, theme["play_border"], game_rect, 1)

    # Determine scale from frame_agent extents (we read config separately below)
    return game_rect


def draw_agent_state(surface, frame_agent, game_rect, cfg, theme, fonts,
                     is_dead, final_score):
    game_w, game_h = cfg["w"], cfg["h"]
    block_size = cfg["block_size"]
    scale = game_rect.width / game_w
    block_px = max(1, int(block_size * scale))

    # Snake
    head_color = theme["snake_head"] if not is_dead else (60, 60, 60)
    body_a = theme["snake_body_base"]
    body_b = theme["snake_body_tail"]
    snake = frame_agent["snake"]
    n_body = max(1, len(snake) - 1)
    for i, pt in enumerate(snake):
        x = game_rect.left + int(pt[0] * scale)
        y = game_rect.top + int(pt[1] * scale)
        if i == 0:
            color = head_color
        else:
            t = (i - 1) / n_body
            if is_dead:
                # Dim grey when dead
                color = (40 + int(20 * (1 - t)), 40 + int(20 * (1 - t)), 40 + int(20 * (1 - t)))
            else:
                color = (
                    int(body_a[0] * (1 - t) + body_b[0] * t),
                    int(body_a[1] * (1 - t) + body_b[1] * t),
                    int(body_a[2] * (1 - t) + body_b[2] * t),
                )
        pygame.draw.rect(surface, color, pygame.Rect(x, y, block_px, block_px))

    # Food (only render if alive — when dead, the food becomes irrelevant)
    if not is_dead:
        food = frame_agent["food"]
        fx = game_rect.left + int(food[0] * scale)
        fy = game_rect.top + int(food[1] * scale)
        pygame.draw.rect(surface, theme["food"],
                         pygame.Rect(fx, fy, block_px, block_px))

    # Score banner below the game (dim grey + "MORT" prefix when dead)
    score_y = game_rect.bottom + 8
    score_color = theme["score_text"] if not is_dead else (140, 140, 140)
    score_text = (f"MORT  —  {final_score}" if is_dead
                  else f"Score : {frame_agent['score']}")
    score_surf = fonts["score"].render(score_text, True, score_color)
    surface.blit(score_surf, score_surf.get_rect(
        center=(game_rect.centerx, score_y + score_surf.get_height() // 2)))

    # Big red diagonal lines forming an X over the dead agent's game
    if is_dead:
        cx, cy = game_rect.center
        r = int(game_rect.width * 0.32)
        pygame.draw.line(surface, (200, 60, 60),
                         (cx - r, cy - r), (cx + r, cy + r), 8)
        pygame.draw.line(surface, (200, 60, 60),
                         (cx - r, cy + r), (cx + r, cy - r), 8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("multi_path", type=str)
    parser.add_argument("--output", "-o", type=str, default=None)
    parser.add_argument("--fps", type=int, default=FPS)
    parser.add_argument("--theme", type=str, default="retro_arcade")
    parser.add_argument("--end-hold", type=int, default=60,
                        help="Extra frames at the end showing final tombstones.")
    parser.add_argument("--still-at", type=int, default=None)
    args = parser.parse_args()

    _ensure_ffmpeg()
    data = json.load(open(args.multi_path))
    theme = get_theme(args.theme)
    cfg = data["config"]
    agents_meta = data["agents"]
    frames = data["frames"]
    stats = {s["id"]: s for s in data["stats"]}

    pygame.init()
    pygame.font.init()
    surface = pygame.Surface((CANVAS_W, CANVAS_H))
    fonts = {
        "title": pygame.font.Font(None, 60),
        "label": pygame.font.Font(None, 44),
        "label_small": pygame.font.Font(None, 32),
        "score": pygame.font.Font(None, 48),
        "cross": pygame.font.Font(None, 260),
    }
    opts = theme.get("options")
    scanline = _build_scanline_layer() if (opts and opts.scanlines) else None

    cell_w = CANVAS_W // 2
    cell_h = (CANVAS_H - HEADER_H) // 2
    cells = [
        pygame.Rect(0, HEADER_H, cell_w, cell_h),
        pygame.Rect(cell_w, HEADER_H, cell_w, cell_h),
        pygame.Rect(0, HEADER_H + cell_h, cell_w, cell_h),
        pygame.Rect(cell_w, HEADER_H + cell_h, cell_w, cell_h),
    ]

    def render_frame_at(fi):
        surface.fill(theme["bg"])
        # Top header
        title_surf = fonts["title"].render(
            data.get("title", "L'évolution d'une IA  ·  4 stades"), True, theme["gen_text"])
        surface.blit(title_surf, title_surf.get_rect(center=(CANVAS_W // 2, HEADER_H // 2)))

        for i, (cell, ag_meta) in enumerate(zip(cells, agents_meta)):
            ag_frame = frames[fi]["agents"][i]
            st = stats[ag_meta["id"]]
            is_dead = not ag_frame["alive"]
            game_rect = draw_quadrant(
                surface, ag_frame, cell, ag_meta["label"],
                theme, fonts, is_dead, st["final_score"])
            draw_agent_state(
                surface, ag_frame, game_rect, cfg, theme, fonts,
                is_dead, st["final_score"])

        if scanline is not None:
            surface.blit(scanline, (0, 0))

    # ── Still path ──────────────────────────────────────────────────────────
    if args.still_at is not None:
        idx = max(0, min(args.still_at, len(frames) - 1))
        render_frame_at(idx)
        out_path = Path(args.output or
                        Path(args.multi_path).with_suffix(".png").name)
        pygame.image.save(surface, str(out_path))
        print(f"✓ {out_path} (frame {idx}/{len(frames)-1})")
        return

    # ── MP4 path ────────────────────────────────────────────────────────────
    out_path = Path(args.output or Path(args.multi_path).with_suffix(".mp4").name)
    tmp_dir = Path(tempfile.mkdtemp(prefix="snake_multi_"))
    n = len(frames)
    print(f"→ Rendering {n} + {args.end_hold} frames · theme={args.theme}")

    out_idx = 0
    for i in range(n):
        render_frame_at(i)
        pygame.image.save(surface, str(tmp_dir / f"frame_{out_idx:06d}.png"))
        out_idx += 1
        if i % 200 == 0 or i == n - 1:
            print(f"   {i+1}/{n}")

    # End hold: freeze last frame for dramatic effect
    if args.end_hold > 0 and n > 0:
        for _ in range(args.end_hold):
            shutil.copyfile(
                tmp_dir / f"frame_{out_idx-1:06d}.png",
                tmp_dir / f"frame_{out_idx:06d}.png",
            )
            out_idx += 1

    cmd = [
        "ffmpeg", "-y",
        "-framerate", str(args.fps),
        "-i", str(tmp_dir / "frame_%06d.png"),
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "18",
        str(out_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    shutil.rmtree(tmp_dir)

    print(f"\n✓ {out_path}")


if __name__ == "__main__":
    main()
