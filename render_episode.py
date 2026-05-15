"""Replay an episode JSON to a TikTok-ready MP4 (1080×1920 @ N fps).

Layout is fixed; the look comes from `themes.py` and is selectable via --theme.
Phase 1 baseline visuals: food pulse, optional CRT scanlines, optional glow on
snake head and food, score history mini-graph, Q-value bars per output neuron.

Usage:
    python render_episode.py runs/.../episodes/gen_000100.json --theme retro_arcade
    python render_episode.py --list-themes
"""

import argparse
import math
import random
import shutil
import subprocess
import tempfile
from pathlib import Path

import pygame

from episode import Episode, load_episode
from themes import get_theme, list_themes


CANVAS_W = 1080
CANVAS_H = 1920
FPS = 60


class ParticleSystem:
    """Lightweight 2D particles with gravity + drag. Used for apple bursts
    and death explosions."""

    def __init__(self):
        self.particles = []

    def spawn_burst(self, x, y, color, count=24, speed=10, life=(15, 35)):
        for _ in range(count):
            angle = random.uniform(0, 2 * math.pi)
            v = random.uniform(0.3, 1.0) * speed
            self.particles.append({
                "x": float(x), "y": float(y),
                "vx": math.cos(angle) * v,
                "vy": math.sin(angle) * v - random.uniform(1, 3),
                "life": random.randint(*life),
                "max_life": life[1],
                "color": color,
                "size": random.randint(3, 7),
            })

    def update(self):
        keep = []
        for p in self.particles:
            p["x"] += p["vx"]
            p["y"] += p["vy"]
            p["vy"] += 0.35       # gravity
            p["vx"] *= 0.96       # drag
            p["life"] -= 1
            if p["life"] > 0:
                keep.append(p)
        self.particles = keep

    def draw(self, surface):
        for p in self.particles:
            t = max(0.0, p["life"] / p["max_life"])
            alpha = min(255, int(255 * t))
            size = max(1, int(p["size"] * (0.3 + 0.7 * t)))
            s = pygame.Surface((size * 2, size * 2), pygame.SRCALPHA)
            pygame.draw.circle(s, (*p["color"], alpha), (size, size), size)
            surface.blit(s, (int(p["x"]) - size, int(p["y"]) - size))


class ShakeState:
    """Decaying screen shake. Driven by death events."""

    def __init__(self):
        self.intensity = 0.0

    def kick(self, amount=18.0):
        self.intensity = max(self.intensity, amount)

    def offset(self):
        if self.intensity <= 0.5:
            return (0, 0)
        return (
            int(random.uniform(-self.intensity, self.intensity)),
            int(random.uniform(-self.intensity, self.intensity)),
        )

    def step(self, decay=0.85):
        self.intensity *= decay


def _ensure_ffmpeg():
    if shutil.which("ffmpeg") is None:
        raise SystemExit(
            "ffmpeg introuvable. Installe-le : `brew install ffmpeg` (macOS)."
        )


def _build_scanline_layer():
    """Pre-render a translucent scanline pattern, sized to the full canvas."""
    layer = pygame.Surface((CANVAS_W, CANVAS_H), pygame.SRCALPHA)
    layer.fill((0, 0, 0, 0))
    for y in range(0, CANVAS_H, 4):
        pygame.draw.line(layer, (0, 0, 0, 70), (0, y), (CANVAS_W, y))
    return layer


def _glow_blit(surface, color, center, radius, layers=4):
    """Cheap glow: stacked semi-transparent circles."""
    for i in range(layers, 0, -1):
        alpha = int(35 * i / layers)
        r = radius + i * 6
        s = pygame.Surface((r * 2, r * 2), pygame.SRCALPHA)
        pygame.draw.circle(s, (*color, alpha), (r, r), r)
        surface.blit(s, (center[0] - r, center[1] - r))


def _draw_score_history(surface, frames_so_far, rect, theme):
    """Mini step-graph of the score evolution inside the current episode."""
    pygame.draw.rect(surface, theme["graph_bg"], rect)
    pygame.draw.rect(surface, theme["net_border"], rect, 1)
    if len(frames_so_far) < 2:
        return
    max_score = max(1, max(f.score for f in frames_so_far))
    pts = []
    for i, f in enumerate(frames_so_far):
        x = rect.left + int(i * rect.width / max(1, len(frames_so_far) - 1))
        y = rect.bottom - int((f.score / max_score) * (rect.height - 6)) - 3
        pts.append((x, y))
    if len(pts) >= 2:
        pygame.draw.lines(surface, theme["graph_line"], False, pts, 2)


def render_frame(surface, frame, episode, frames_so_far, frame_idx, fonts,
                 theme, scanline_layer=None):
    surface.fill(theme["bg"])
    opts = theme.get("options")

    cfg = episode.config
    game_w, game_h = cfg["w"], cfg["h"]
    block_size = cfg["block_size"]

    # ── Game area ───────────────────────────────────────────────────────────
    scale = min((CANVAS_W - 80) / game_w, 1000 / game_h)
    play_w = int(game_w * scale)
    play_h = int(game_h * scale)
    play_x = (CANVAS_W - play_w) // 2
    play_y = 280
    play_rect = pygame.Rect(play_x, play_y, play_w, play_h)
    pygame.draw.rect(surface, theme["play_bg"], play_rect)
    pygame.draw.rect(surface, theme["play_border"], play_rect, 3)

    block_px = max(1, int(block_size * scale))

    # Food : pulse oscillation in size + optional glow
    fx = play_x + int(frame.food[0] * scale)
    fy = play_y + int(frame.food[1] * scale)
    pulse = (math.sin(frame_idx * 0.18) + 1) * 0.5  # 0..1
    grow = int(pulse * 4)
    if opts and opts.glow:
        _glow_blit(surface, theme["food_glow"],
                   (fx + block_px // 2, fy + block_px // 2),
                   block_px // 2 + grow, layers=5)
    pygame.draw.rect(surface, theme["food"],
                     pygame.Rect(fx - grow, fy - grow,
                                 block_px + 2 * grow, block_px + 2 * grow))

    # Snake : head → body → tail color blend
    head_color = theme["snake_head"]
    body_a = theme["snake_body_base"]
    body_b = theme["snake_body_tail"]
    n_body = max(1, len(frame.snake) - 1)
    for i, pt in enumerate(frame.snake):
        x = play_x + int(pt[0] * scale)
        y = play_y + int(pt[1] * scale)
        if i == 0:
            color = head_color
            if opts and opts.glow:
                _glow_blit(surface, head_color,
                           (x + block_px // 2, y + block_px // 2),
                           block_px // 2, layers=4)
        else:
            t = (i - 1) / n_body
            color = (
                int(body_a[0] * (1 - t) + body_b[0] * t),
                int(body_a[1] * (1 - t) + body_b[1] * t),
                int(body_a[2] * (1 - t) + body_b[2] * t),
            )
        pygame.draw.rect(surface, color, pygame.Rect(x, y, block_px, block_px))

    # ── Header (gen + big score) ────────────────────────────────────────────
    gen_text = f"Génération {episode.metadata.generation}"
    gen_surf = fonts["label"].render(gen_text, True, theme["gen_text"])
    surface.blit(gen_surf, gen_surf.get_rect(center=(CANVAS_W // 2, 70)))

    score_surf = fonts["score"].render(str(frame.score), True, theme["score_text"])
    surface.blit(score_surf, score_surf.get_rect(center=(CANVAS_W // 2, 180)))

    # Score history graph, top-left
    history_rect = pygame.Rect(40, 40, 280, 100)
    _draw_score_history(surface, frames_so_far, history_rect, theme)
    title = fonts["tiny"].render("SCORE", True, theme["label"])
    surface.blit(title, (history_rect.left + 4, history_rect.top - 22))

    # ── Network ─────────────────────────────────────────────────────────────
    net_y = play_y + play_h + 50
    net_h = CANVAS_H - net_y - 60
    net_rect = pygame.Rect(40, net_y, CANVAS_W - 80, net_h)
    pygame.draw.rect(surface, theme["net_bg"], net_rect)
    pygame.draw.rect(surface, theme["net_border"], net_rect, 2)

    n_input = len(frame.state)
    n_hidden = len(frame.activations) if frame.activations else 0
    n_output = len(frame.q_values)

    if n_hidden == 0:
        return

    max_display_hidden = 24
    if n_hidden > max_display_hidden:
        step = n_hidden / max_display_hidden
        display_indices = [int(i * step) for i in range(max_display_hidden)]
    else:
        display_indices = list(range(n_hidden))

    def col(n, x, top, bot):
        if n == 1:
            return [(x, (top + bot) // 2)]
        s = (bot - top) / (n - 1)
        return [(x, int(top + i * s)) for i in range(n)]

    pad_x = 100
    col_in_x = 40 + pad_x
    col_hid_x = CANVAS_W // 2
    col_out_x = CANVAS_W - 40 - pad_x
    top = net_y + 30
    bot = net_y + net_h - 30

    pos_in = col(n_input, col_in_x, top, bot)
    pos_hid = col(len(display_indices), col_hid_x, top, bot)
    pos_out = col(n_output, col_out_x, top, bot)

    max_act = max(frame.activations) if frame.activations else 1.0
    max_act = max(max_act, 1e-6)

    for ip in pos_in:
        for hp in pos_hid:
            pygame.draw.line(surface, theme["connection"], ip, hp, 1)
    for hp in pos_hid:
        for op in pos_out:
            pygame.draw.line(surface, theme["connection"], hp, op, 1)

    for i, p in enumerate(pos_in):
        active = bool(frame.state[i]) if i < n_input else False
        color = theme["neuron_in_on"] if active else theme["neuron_in_off"]
        pygame.draw.circle(surface, color, p, 10)

    base = theme["neuron_hidden"]
    for plot_i, real_i in enumerate(display_indices):
        a = max(0.0, frame.activations[real_i] / max_act)
        intensity = 0.3 + 0.7 * a
        color = (
            int(base[0] * intensity),
            int(base[1] * intensity),
            int(base[2] * intensity),
        )
        pygame.draw.circle(surface, color, pos_hid[plot_i], 8)

    chosen = frame.action.index(1) if 1 in frame.action else -1
    output_labels = ["Tout droit", "Droite", "Gauche"]

    # Q-value bars per output neuron
    q_min = min(frame.q_values) if frame.q_values else 0.0
    q_max = max(frame.q_values) if frame.q_values else 1.0
    q_range = max(q_max - q_min, 1e-6)

    for i, p in enumerate(pos_out):
        if i == chosen:
            pygame.draw.circle(surface, theme["neuron_out_chosen"], p, 16)
        else:
            pygame.draw.circle(surface, theme["neuron_out"], p, 10)
        lbl = fonts["small"].render(output_labels[i], True, theme["label"])
        surface.blit(lbl, (p[0] + 28, p[1] - 18))

        # Q-bar
        q_norm = (frame.q_values[i] - q_min) / q_range
        bar_w = int(80 * q_norm)
        bar_rect = pygame.Rect(p[0] + 28, p[1] + 12, max(4, bar_w), 6)
        bar_color = theme["neuron_out_chosen"] if i == chosen else theme["graph_line"]
        pygame.draw.rect(surface, bar_color, bar_rect)

    # ── Scanlines overlay (retro CRT) ───────────────────────────────────────
    if opts and opts.scanlines and scanline_layer is not None:
        surface.blit(scanline_layer, (0, 0))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("episode_path", nargs="?", type=str)
    parser.add_argument("--output", "-o", type=str, default=None)
    parser.add_argument("--fps", type=int, default=FPS)
    parser.add_argument("--theme", type=str, default="cyberpunk_dark")
    parser.add_argument("--list-themes", action="store_true")
    parser.add_argument("--keep-frames", action="store_true")
    parser.add_argument("--still-at", type=int, default=None,
                        help="Render a single PNG at frame index instead of MP4")
    parser.add_argument("--death-freeze", type=int, default=30,
                        help="Extra frames rendered after a death event "
                             "(particles + decaying shake). 0 to disable.")
    args = parser.parse_args()

    if args.list_themes:
        for t in list_themes():
            print(t)
        return

    if not args.episode_path:
        parser.error("episode_path required (or use --list-themes)")

    _ensure_ffmpeg()

    ep_path = Path(args.episode_path)
    episode = load_episode(ep_path)
    theme = get_theme(args.theme)

    suffix = "png" if args.still_at is not None else "mp4"
    out_path = Path(args.output or f"{ep_path.stem}_{args.theme}.{suffix}")

    pygame.init()
    pygame.font.init()
    surface = pygame.Surface((CANVAS_W, CANVAS_H))
    fonts = {
        "score": pygame.font.Font(None, 220),
        "label": pygame.font.Font(None, 56),
        "small": pygame.font.Font(None, 36),
        "tiny": pygame.font.Font(None, 28),
    }
    opts = theme.get("options")
    scanline_layer = _build_scanline_layer() if (opts and opts.scanlines) else None

    # ── Single-still path ──────────────────────────────────────────────────
    if args.still_at is not None:
        idx = max(0, min(args.still_at, len(episode.frames) - 1))
        frames_so_far = episode.frames[: idx + 1]
        render_frame(surface, episode.frames[idx], episode,
                     frames_so_far, idx, fonts, theme, scanline_layer)
        pygame.image.save(surface, str(out_path))
        print(f"✓ {out_path} (frame {idx}/{len(episode.frames)-1}, theme={args.theme})")
        return

    # ── Full MP4 path ──────────────────────────────────────────────────────
    tmp_dir = Path(tempfile.mkdtemp(prefix="snake_render_"))
    n = len(episode.frames)
    print(f"→ Rendering {n} frames · theme={args.theme} → {tmp_dir}")

    # Layout constants needed to spawn particles at game-space positions
    cfg = episode.config
    play_scale = min((CANVAS_W - 80) / cfg["w"], 1000 / cfg["h"])
    play_x = (CANVAS_W - int(cfg["w"] * play_scale)) // 2
    play_y = 280
    block_px = max(1, int(cfg["block_size"] * play_scale))

    particles = ParticleSystem()
    shake = ShakeState()
    work_surf = pygame.Surface((CANVAS_W, CANVAS_H))
    out_idx = 0

    frames_so_far = []
    for i, frame in enumerate(episode.frames):
        frames_so_far.append(frame)

        # Event reactions — spawn particles + kick shake before rendering
        if frame.event == "ate_food" and frame.snake:
            hx = play_x + int(frame.snake[0][0] * play_scale) + block_px // 2
            hy = play_y + int(frame.snake[0][1] * play_scale) + block_px // 2
            particles.spawn_burst(hx, hy, theme["food"],
                                  count=30, speed=12, life=(15, 30))
        elif frame.event == "death" and frame.snake:
            hx = play_x + int(frame.snake[0][0] * play_scale) + block_px // 2
            hy = play_y + int(frame.snake[0][1] * play_scale) + block_px // 2
            particles.spawn_burst(hx, hy, theme["snake_head"],
                                  count=60, speed=20, life=(25, 50))
            particles.spawn_burst(hx, hy, theme["food"],
                                  count=20, speed=14, life=(20, 40))
            shake.kick(28.0)

        # Render frame to work surface (no scanlines here)
        render_frame(work_surf, frame, episode, frames_so_far, i,
                     fonts, theme, scanline_layer=None)
        particles.update()
        particles.draw(work_surf)

        # Blit to final canvas with shake offset
        dx, dy = shake.offset()
        shake.step()
        surface.fill(theme["bg"])
        surface.blit(work_surf, (dx, dy))

        # Scanlines stay anchored to the screen, not the shaken content
        if scanline_layer is not None:
            surface.blit(scanline_layer, (0, 0))

        pygame.image.save(surface, str(tmp_dir / f"frame_{out_idx:06d}.png"))
        out_idx += 1
        if i % 100 == 0 or i == n - 1:
            print(f"   {i+1}/{n}")

        # Death freeze: hold the final frame while particles fall + shake decays
        if frame.event == "death" and args.death_freeze > 0:
            for k in range(args.death_freeze):
                render_frame(work_surf, frame, episode, frames_so_far, i,
                             fonts, theme, scanline_layer=None)
                particles.update()
                particles.draw(work_surf)
                dx, dy = shake.offset()
                shake.step()
                surface.fill(theme["bg"])
                surface.blit(work_surf, (dx, dy))
                if scanline_layer is not None:
                    surface.blit(scanline_layer, (0, 0))
                pygame.image.save(surface, str(tmp_dir / f"frame_{out_idx:06d}.png"))
                out_idx += 1

    print(f"→ Encoding → {out_path}")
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

    if args.keep_frames:
        print(f"  Frames kept at {tmp_dir}")
    else:
        shutil.rmtree(tmp_dir)

    print(f"\n✓ {out_path}")


if __name__ == "__main__":
    main()
