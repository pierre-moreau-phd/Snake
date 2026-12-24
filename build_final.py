"""Montage final : hook lent (+2 cartons) → CARTON DÉFI → comparatif (fluide puis
remplissage accéléré, finit sur le verdict) → CARTON GAGNANT.
Le défi annonce l'enjeu, le gagnant referme la boucle du hook (« sans IA »)."""
import os
import subprocess
import pygame

H = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "compare")
FF = "ffmpeg"
V = ["-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-r", "30"]
A = ["-c:a", "aac"]
GREEN = (159, 239, 143)
SIL = ["-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono"]


def run(args):
    subprocess.run([FF, "-y", *args], check=True, capture_output=True)


def make_png(txt, fs, path, w=1080, band_h=210):
    """Bandeau semi-transparent (cartons du hook, par-dessus le jeu)."""
    font = pygame.font.Font(None, fs)
    lbl = font.render(txt, True, GREEN)
    surf = pygame.Surface((w, band_h), pygame.SRCALPHA)
    bw, bh = lbl.get_width() + 90, lbl.get_height() + 44
    box = pygame.Surface((bw, bh), pygame.SRCALPHA)
    box.fill((0, 0, 0, 220))
    pygame.draw.rect(box, (60, 120, 60, 200), box.get_rect(), 3)
    surf.blit(box, ((w - bw) // 2, (band_h - bh) // 2))
    surf.blit(lbl, ((w - lbl.get_width()) // 2, (band_h - lbl.get_height()) // 2))
    pygame.image.save(surf, path)


def make_card(lines, path, fs=76):
    """Carton plein écran (fond noir + texte centré multi-lignes)."""
    surf = pygame.Surface((1080, 1920))
    surf.fill((8, 14, 8))
    font = pygame.font.Font(None, fs)
    rend = [font.render(l, True, GREEN) for l in lines]
    th = sum(r.get_height() for r in rend) + 44 * (len(rend) - 1)
    y = (1920 - th) // 2
    for r in rend:
        surf.blit(r, ((1080 - r.get_width()) // 2, y))
        y += r.get_height() + 44
    pygame.image.save(surf, path)


pygame.init()
pygame.font.init()
make_png("Snake joué à la perfection", 66, f"{H}/hk0.png")
make_png("Sans la moindre IA", 76, f"{H}/hk1.png")
make_card(["4 façons de jouer à Snake.", "Laquelle gagne ?"], f"{H}/card_defi.png", 78)
make_card(["Le gagnant : l'algo parfait.", "Sans aucune IA."], f"{H}/card_gagnant.png", 68)
make_card(["Deux de ces IA", "copient l'algo parfait"], f"{H}/card_copie.png", 76)

# 1. Hook lent + 2 cartons
run(["-i", f"{H}/hook_fullscreen.mp4", *V, *A, f"{H}/seg_hook.mp4"])
run(["-i", f"{H}/seg_hook.mp4", "-i", f"{H}/hk0.png", "-i", f"{H}/hk1.png",
     "-filter_complex",
     "[0:v][1:v]overlay=0:290:enable='between(t,0,2)'[a];"
     "[a][2:v]overlay=0:290:enable='between(t,2,4)'[v]",
     "-map", "[v]", "-map", "0:a", *V, *A, f"{H}/seg_hook_txt.mp4"])

# 2. Carton défi (2.5 s) et 4. carton gagnant (3 s), plein écran silencieux
run(["-loop", "1", "-t", "2.5", "-i", f"{H}/card_defi.png", *SIL, *V, *A, "-shortest", f"{H}/seg_defi.mp4"])
run(["-loop", "1", "-t", "3", "-i", f"{H}/card_gagnant.png", *SIL, *V, *A, "-shortest", f"{H}/seg_gagnant.mp4"])
run(["-loop", "1", "-t", "2.6", "-i", f"{H}/card_copie.png", *SIL, *V, *A, "-shortest", f"{H}/seg_copie.mp4"])

# 5. Concat : hook → défi → comparatif → gagnant
run(["-i", f"{H}/seg_hook_txt.mp4", "-i", f"{H}/seg_defi.mp4", "-i", f"{H}/seg_copie.mp4",
     "-i", f"{H}/comparatif_sonifie.mp4", "-i", f"{H}/seg_gagnant.mp4",
     "-filter_complex",
     "[0:v][0:a][1:v][1:a][2:v][2:a][3:v][3:a][4:v][4:a]concat=n=5:v=1:a=1[v][a]",
     "-map", "[v]", "-map", "[a]", *V, *A, f"{H}/comparatif_final.mp4"])

print("ok -> comparatif_final.mp4")
