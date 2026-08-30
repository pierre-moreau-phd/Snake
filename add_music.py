"""Ajoute un lit musical AMBIANT (pad harmonique procédural, sans percussion) SOUS le
son pur (sonification), ducké + crescendo vers le verdict. Le son pur reste roi.
Progression douce en La mineur (Am - F - C - G), pads tenus + crossfades."""
import wave
import subprocess

import numpy as np

H = "/Users/pierre/Projets/videos/Snake/runs/compare"
FF = "/opt/homebrew/bin/ffmpeg"
SR = 44100
SRC = f"{H}/comparatif_final.mp4"
BED = f"{H}/bed.wav"
OUT = f"{H}/comparatif_music.mp4"

CHORDS = [
    [220.00, 261.63, 329.63],   # Am
    [174.61, 220.00, 261.63],   # F
    [261.63, 329.63, 392.00],   # C
    [196.00, 246.94, 293.66],   # G
]


def pad_chord(freqs, n, sr):
    t = np.arange(n) / sr
    sig = np.zeros(n)
    for f in freqs:
        for octave in (0.5, 1.0):          # + une octave grave (chaleur)
            for det in (-1, 1):            # détune léger (épaisseur de pad)
                sig += np.sin(2 * np.pi * f * octave * (1 + det * 0.002) * t)
    return sig / (len(freqs) * 4)


def ambient(dur, sr):
    seg = int(sr * 5.0)                     # 5 s par accord
    xf = int(sr * 1.4)                      # crossfade
    out = np.zeros(int(sr * dur) + seg)
    pos, i = 0, 0
    while pos < int(sr * dur):
        block = pad_chord(CHORDS[i % len(CHORDS)], seg, sr)
        env = np.ones(seg)
        env[:xf] = np.linspace(0, 1, xf)
        env[-xf:] = np.linspace(1, 0, xf)
        out[pos:pos + seg] += block * env
        pos += seg - xf
        i += 1
    out = out[:int(sr * dur)]
    t = np.arange(len(out)) / sr
    out *= (1 + 0.08 * np.sin(2 * np.pi * 0.15 * t))   # LFO doux (mouvement)
    out *= np.linspace(0.6, 1.12, len(out))            # crescendo vers le verdict
    return out


def main():
    dur = float(subprocess.check_output(
        ["/opt/homebrew/bin/ffprobe", "-v", "error", "-show_entries",
         "format=duration", "-of", "csv=p=0", SRC]).strip())
    bed = ambient(dur, SR)
    fi, fo = int(1.0 * SR), int(1.5 * SR)
    bed[:fi] *= np.linspace(0, 1, fi)
    bed[-fo:] *= np.linspace(1, 0, fo)
    bed = bed / (np.max(np.abs(bed)) or 1.0) * 0.9

    with wave.open(BED, "w") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((bed * 32767).astype(np.int16).tobytes())

    subprocess.run([FF, "-y", "-i", SRC, "-i", BED, "-filter_complex",
                    "[1:a]volume=0.32[bg];[0:a][bg]amix=inputs=2:normalize=0[a]",
                    "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", OUT],
                   check=True, capture_output=True)
    print(f"ok ({dur:.1f}s) -> {OUT}")


if __name__ == "__main__":
    main()
