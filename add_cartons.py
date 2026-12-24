"""Ajoute 4 cartons de texte sobres (le propos) sur le comparatif.
Comme ce ffmpeg n'a pas drawtext, on rend les cartons en PNG (pygame) puis on les
superpose avec le filtre `overlay` aux bons instants. Bandeau bas, semi-transparent."""
import os
import subprocess
import pygame

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "compare")
SRC = f"{HERE}/comparatif_hook.mp4"
OUT = f"{HERE}/comparatif_final.mp4"
W = 1080
BAND_H = 170

# (texte, t_début, t_fin, taille police)
CARTONS = [
    ("Un algo bête face à des IA", 3.0, 7.5, 58),
    ("Les 2 IA meurent. Le simple algo gagne.", 13.0, 18.0, 50),
    ("Une voit. Une est aveugle.", 34.0, 40.0, 58),
    ("La vue décide tout.", 56.0, 64.5, 66),
]
GREEN = (159, 239, 143)


def make_png(txt, fs, path):
    font = pygame.font.Font(None, fs)
    lbl = font.render(txt, True, GREEN)
    surf = pygame.Surface((W, BAND_H), pygame.SRCALPHA)
    bw, bh = lbl.get_width() + 70, lbl.get_height() + 36
    box = pygame.Surface((bw, bh), pygame.SRCALPHA)
    box.fill((0, 0, 0, 205))
    pygame.draw.rect(box, (60, 120, 60, 180), box.get_rect(), 2)
    surf.blit(box, ((W - bw) // 2, (BAND_H - bh) // 2))
    surf.blit(lbl, ((W - lbl.get_width()) // 2, (BAND_H - lbl.get_height()) // 2))
    pygame.image.save(surf, path)


def main():
    pygame.init()
    pygame.font.init()
    pngs = []
    for i, (txt, a, b, fs) in enumerate(CARTONS):
        p = f"{HERE}/carton_{i}.png"
        make_png(txt, fs, p)
        pngs.append((p, a, b))

    inputs = ["-i", SRC]
    for p, _, _ in pngs:
        inputs += ["-i", p]
    chains, prev = [], "[0:v]"
    for i, (p, a, b) in enumerate(pngs):
        out = f"[v{i}]" if i < len(pngs) - 1 else "[vf]"
        chains.append(f"{prev}[{i+1}:v]overlay=0:H-h-70:enable='between(t,{a},{b})'{out}")
        prev = out
    fc = ";".join(chains)
    subprocess.run(["ffmpeg", "-y", *inputs, "-filter_complex", fc,
                    "-map", "[vf]", "-map", "0:a", "-c:a", "copy", "-pix_fmt", "yuv420p", OUT],
                   check=True, capture_output=True)
    print(f"ok -> {OUT}")


if __name__ == "__main__":
    main()
