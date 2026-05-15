"""Visual themes for the Snake renderer.

Each theme is a dict of color tokens consumed by render_episode.py. To compare
palettes side-by-side, just call render_episode with --theme <name>; the layout
stays identical so only the look changes.

Themes are intentionally flat (no nesting) to keep the renderer's draw calls
boring: `theme["snake_head"]` everywhere, never `theme["snake"]["head"]`.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ThemeOptions:
    """Per-theme visual effect toggles."""
    scanlines: bool = False           # CRT scanlines overlay (retro)
    glow: bool = False                # additional glow halos on snake/food
    pixel_grid: bool = False          # subtle grid in the play area


THEMES = {
    # ── Cyberpunk dark ──────────────────────────────────────────────────────
    # Purple/cyan/pink. Modern AI aesthetic, slightly oversaturated on TikTok.
    "cyberpunk_dark": {
        "bg": (10, 5, 25),
        "play_bg": (18, 12, 38),
        "play_border": (140, 60, 200),
        "snake_head": (255, 80, 255),
        "snake_body_base": (0, 220, 255),
        "snake_body_tail": (90, 50, 180),
        "food": (255, 50, 130),
        "food_glow": (255, 0, 100),
        "score_text": (255, 255, 255),
        "gen_text": (180, 140, 255),
        "net_bg": (12, 8, 28),
        "net_border": (140, 60, 200),
        "neuron_in_on": (0, 255, 200),
        "neuron_in_off": (40, 30, 70),
        "neuron_hidden": (255, 100, 255),
        "neuron_out": (60, 30, 90),
        "neuron_out_chosen": (255, 50, 130),
        "label": (200, 180, 240),
        "connection": (60, 40, 100),
        "graph_line": (0, 255, 220),
        "graph_bg": (15, 10, 35),
        "options": ThemeOptions(glow=True),
    },

    # ── Retro arcade (vert phosphore) ───────────────────────────────────────
    # Hommage Nokia / arcade CRT. Vert/jaune phosphore sur fond noir profond.
    "retro_arcade": {
        "bg": (0, 8, 0),
        "play_bg": (0, 14, 0),
        "play_border": (60, 200, 60),
        "snake_head": (180, 255, 120),
        "snake_body_base": (80, 220, 80),
        "snake_body_tail": (30, 100, 30),
        "food": (255, 220, 60),
        "food_glow": (255, 180, 30),
        "score_text": (180, 255, 120),
        "gen_text": (100, 200, 100),
        "net_bg": (0, 10, 0),
        "net_border": (60, 200, 60),
        "neuron_in_on": (180, 255, 120),
        "neuron_in_off": (30, 80, 30),
        "neuron_hidden": (255, 220, 60),
        "neuron_out": (60, 100, 60),
        "neuron_out_chosen": (255, 220, 60),
        "label": (140, 220, 140),
        "connection": (40, 90, 40),
        "graph_line": (180, 255, 120),
        "graph_bg": (0, 12, 0),
        "options": ThemeOptions(scanlines=True, glow=True),
    },

    # ── Hybrid : phosphore + accents cyber ──────────────────────────────────
    # Snake en phosphore, réseau en cyan/pink. Punchy + lisible.
    "hybrid": {
        "bg": (5, 8, 18),
        "play_bg": (10, 16, 28),
        "play_border": (80, 180, 220),
        "snake_head": (140, 255, 120),
        "snake_body_base": (60, 220, 140),
        "snake_body_tail": (30, 90, 80),
        "food": (255, 100, 180),
        "food_glow": (255, 50, 140),
        "score_text": (240, 255, 220),
        "gen_text": (140, 220, 255),
        "net_bg": (10, 12, 25),
        "net_border": (80, 180, 220),
        "neuron_in_on": (140, 255, 120),
        "neuron_in_off": (30, 50, 60),
        "neuron_hidden": (120, 220, 255),
        "neuron_out": (60, 30, 70),
        "neuron_out_chosen": (255, 100, 180),
        "label": (200, 220, 240),
        "connection": (40, 80, 110),
        "graph_line": (140, 255, 200),
        "graph_bg": (12, 16, 30),
        "options": ThemeOptions(glow=True),
    },
}


def get_theme(name: str) -> dict:
    if name not in THEMES:
        raise ValueError(
            f"Unknown theme: {name!r}. Available: {sorted(THEMES)}"
        )
    return THEMES[name]


def list_themes() -> list:
    return sorted(THEMES.keys())
