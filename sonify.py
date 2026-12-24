"""Sonifie le comparatif Snake façon « 15 Sorting Algorithms » : chaque pomme mangée
= une note (fréquence ∝ score → montée continue satisfaisante), chaque mort = un son
grave sec. On mixe les 4 agents en un WAV mono, puis on le mux sur la vidéo (ffmpeg).

Usage : python sonify.py   (lit runs/compare/hetero_long.json + comparatif_long.mp4)
"""
import os
import json
import wave
import subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
JSON = f"{HERE}/runs/compare/hetero_long.json"
VIDEO = f"{HERE}/runs/compare/comparatif_long.mp4"
WAV = f"{HERE}/runs/compare/sonif.wav"
OUT = f"{HERE}/runs/compare/comparatif_sonifie.mp4"
FPS = 30
SR = 44100
END_HOLD = 60          # render_multi ajoute 60 frames de fin


# gamme pentatonique majeure sur 3 octaves (C4→) : la note monte avec le score et
# reste toujours consonante → mélodique plutôt que « bip-bip » continu
PENTA = [220.0 * 2 ** ((d + 12 * o) / 12) for o in range(2) for d in (0, 2, 4, 7, 9)]  # A3, 2 octaves médium


def freq_for(score):
    return 200 + score * 2.5      # montée progressive : de plus en plus aigu au fil du remplissage


def note(freq, dur=0.07, amp=0.22):
    n = int(SR * dur)
    t = np.arange(n) / SR
    env = np.ones(n)
    a, d = int(0.005 * SR), int(0.05 * SR)
    env[:a] = np.linspace(0, 1, a)
    env[-d:] = np.linspace(1, 0, d)
    return amp * np.sin(2 * np.pi * freq * t) * env


def death_sound(dur=0.4, amp=0.5):
    n = int(SR * dur)
    t = np.arange(n) / SR
    f = np.linspace(150, 45, n)          # descente grave = « game over »
    return amp * np.sin(2 * np.pi * f * t) * np.exp(-4 * t)


def add(buf, sig, t0):
    i0 = int(t0 * SR)
    buf[i0:i0 + len(sig)] += sig[:max(0, len(buf) - i0)]


def main():
    data = json.load(open(JSON))
    frames = data["frames"]
    total = np.zeros(int(SR * (len(frames) + END_HOLD) / FPS) + SR)
    prev = [0] * len(data["agents"])
    for fi, fr in enumerate(frames):
        t0 = fi / FPS
        for ai, ag in enumerate(fr["agents"]):
            if ag["score"] > prev[ai]:                       # a mangé
                add(total, note(freq_for(ag["score"])), t0)
            prev[ai] = ag["score"]
    for st in data["stats"]:                                 # morts
        if st.get("death_frame") is not None:
            add(total, death_sound(), st["death_frame"] / FPS)

    total = (total / (np.max(np.abs(total)) or 1.0) * 0.9 * 32767).astype(np.int16)
    with wave.open(WAV, "w") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(total.tobytes())
    print(f"✓ {WAV} ({len(total)/SR:.1f}s)")
    subprocess.run(["ffmpeg", "-y", "-i", VIDEO, "-i", WAV,
                    "-c:v", "copy", "-c:a", "aac", "-shortest", OUT],
                   check=True, capture_output=True)
    print(f"✓ {OUT}")


if __name__ == "__main__":
    main()
