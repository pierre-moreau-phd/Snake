"""Cold open : l'ALGO PARFAIT (solveur hamiltonien) remplit la grille, PLEIN ÉCRAN
(1080×1920), sonifié façon « 15 Sorting Algorithms » (une note par pomme, montée
continue). Réutilise le dessin de render_multi + la synthèse de sonify.

Usage : python render_solo.py [max_frames] [stride]   (défaut 150000 / 225)
"""
import os
import sys
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np
import pygame

from snake_game import SnakeGameAI
from solver import make_solver
from themes import get_theme
from render_multi import (CANVAS_W, CANVAS_H, FPS, draw_quadrant, draw_agent_state,
                          _build_scanline_layer, _ensure_ffmpeg)
from sonify import note, add, SR, freq_for

COLS = ROWS = 28
BLOCK = 20
HERE = os.path.dirname(os.path.abspath(__file__))
MUET = f"{HERE}/runs/compare/cold_open_muet.mp4"
WAV = f"{HERE}/runs/compare/cold_open.wav"
OUT = f"{HERE}/runs/compare/cold_open.mp4"
LABEL = ""          # cold open épuré : juste le jeu + le score, le message vient du son


def main():
    max_frames = int(sys.argv[1]) if len(sys.argv) > 1 else 150_000
    stride = int(sys.argv[2]) if len(sys.argv) > 2 else 225
    game = SnakeGameAI(w=COLS * BLOCK, h=ROWS * BLOCK, block_size=BLOCK, headless=True, timeout_factor=10**9)
    pol, _ = make_solver(COLS, ROWS, BLOCK)
    frames = []
    for fi in range(max_frames):
        if game.score >= 770:
            break
        _, done, _ = game.play_step(pol(game))
        if done:
            break
        if fi % stride == 0:
            frames.append({"snake": [list(p) for p in game.snake],
                           "food": list(game.food) if game.food else [0, 0],
                           "direction": game.direction.name, "score": int(game.score), "alive": True})
    print(f"{len(frames)} frames · score final {game.score}", flush=True)

    _ensure_ffmpeg()
    pygame.init()
    pygame.font.init()
    theme = get_theme("retro_arcade")
    fonts = {"title": pygame.font.Font(None, 60), "label": pygame.font.Font(None, 52),
             "score": pygame.font.Font(None, 56), "cross": pygame.font.Font(None, 260)}
    scanline = _build_scanline_layer()
    opts = theme.get("options")
    cfg = {"w": COLS * BLOCK, "h": ROWS * BLOCK, "block_size": BLOCK}
    cell = pygame.Rect(0, 80, CANVAS_W, CANVAS_H - 160)
    surf = pygame.Surface((CANVAS_W, CANVAS_H))
    tmp = Path(tempfile.mkdtemp())
    for i, fr in enumerate(frames):
        surf.fill(theme["bg"])
        gr = draw_quadrant(surf, fr, cell, LABEL, theme, fonts, False, 0)
        draw_agent_state(surf, fr, gr, cfg, theme, fonts, False, 0)
        if opts and opts.scanlines:
            surf.blit(scanline, (0, 0))
        pygame.image.save(surf, str(tmp / f"f{i:05d}.png"))
    subprocess.run(["ffmpeg", "-y", "-framerate", str(FPS), "-i", str(tmp / "f%05d.png"),
                    "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", MUET],
                   check=True, capture_output=True)
    print(f"✓ {MUET}", flush=True)

    total = np.zeros(int(SR * len(frames) / FPS) + SR)
    prev = 0
    for i, fr in enumerate(frames):
        if fr["score"] > prev:
            add(total, note(freq_for(fr["score"])), i / FPS)
        prev = fr["score"]
    total = (total / (np.max(np.abs(total)) or 1.0) * 0.9 * 32767).astype(np.int16)
    with wave.open(WAV, "w") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(total.tobytes())
    subprocess.run(["ffmpeg", "-y", "-i", MUET, "-i", WAV, "-c:v", "copy", "-c:a", "aac", "-shortest", OUT],
                   check=True, capture_output=True)
    print(f"✓ {OUT}", flush=True)


if __name__ == "__main__":
    main()
