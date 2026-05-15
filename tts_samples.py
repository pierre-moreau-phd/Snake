"""Generate TTS samples for the Snake video narration.

For each speaker in SPEAKERS, synthesizes the same line in FR and EN so we
can A/B them. Output to runs/tts_samples/<speaker>_<lang>.wav.

Run with:
    COQUI_TOS_AGREED=1 python3 tts_samples.py
"""

import os
import sys
from pathlib import Path

import torch

# Monkey-patch shim — transformers 5.x removed isin_mps_friendly that coqui-tts
# 0.27 still imports. Replace with the equivalent torch.isin.
import transformers.pytorch_utils as _pu
if not hasattr(_pu, "isin_mps_friendly"):
    _pu.isin_mps_friendly = torch.isin

from TTS.api import TTS


SPEAKERS = [
    "Damien Black",       # M — calme mystérieux (cible Code Bullet)
    "Andrew Chipper",     # M — énergique chipper
    "Alma María",         # F — chaleureuse
    "Craig Gutsy",        # M — distinctif gravelly
]

TEXTS = {
    "fr": (
        "Cette intelligence artificielle n'a jamais vu un jeu de Snake. "
        "Regardez ce qui se passe en quelques heures d'entraînement. "
        "Génération mille : score quarante-sept."
    ),
    "en": (
        "This artificial intelligence has never seen Snake before. "
        "Watch what happens after a few hours of training. "
        "Generation one thousand: score forty-seven."
    ),
}


def main():
    out_dir = Path("runs/tts_samples")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading XTTS-v2 on CPU…")
    tts = TTS(
        "tts_models/multilingual/multi-dataset/xtts_v2",
        progress_bar=False,
        gpu=False,
    )
    print(f"Loaded. Generating {len(SPEAKERS) * len(TEXTS)} samples.")

    for speaker in SPEAKERS:
        speaker_slug = speaker.lower().replace(" ", "_").replace("í", "i")
        for lang, text in TEXTS.items():
            out_path = out_dir / f"{speaker_slug}_{lang}.wav"
            if out_path.exists():
                print(f"  skip {out_path}")
                continue
            print(f"  → {out_path}")
            tts.tts_to_file(
                text=text,
                speaker=speaker,
                language=lang,
                file_path=str(out_path),
            )

    print(f"\nDone. Samples in {out_dir.resolve()}")


if __name__ == "__main__":
    main()
