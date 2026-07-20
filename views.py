"""Les deux 'vues' que l'IA reçoit — le cœur de l'expérience.

- basic : les 11 bits historiques (danger local + direction + direction pomme).
          Vue de TUNNEL : ne dit ni OÙ on est dans la grille, ni la forme du corps.
- rich  : les 11 bits + la POSITION ABSOLUE de la tête (col/cols, row/rows).
          C'est l'info dont le cycle hamiltonien a besoin → devrait lever l'ambiguïté.
"""
import numpy as np


def basic_state(game, cols, rows, block):
    return np.asarray(game.get_state(), dtype=np.float32)                       # 11


def rich_state(game, cols, rows, block):
    base = np.asarray(game.get_state(), dtype=np.float32)                       # 11
    c = (game.head[0] // block) / cols                                          # position absolue normalisée
    r = (game.head[1] // block) / rows
    return np.concatenate([base, [c, r]]).astype(np.float32)                    # 13


VIEWS = {"basic": (basic_state, 11), "rich": (rich_state, 13)}
