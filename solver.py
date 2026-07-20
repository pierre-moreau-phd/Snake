"""Solveur PARFAIT de Snake par cycle hamiltonien.

Pas d'IA : un cycle fixe qui visite toutes les cases une fois et boucle. En le
suivant, le serpent ne se mord JAMAIS et finit toujours par remplir la grille →
IMBATTABLE. Contrepartie : il ignore la pomme (il suit le cycle) → lent et « bête ».

Rôle dans l'épisode « a-t-on vraiment besoin d'une IA ? » : le MAÎTRE parfait, qui
génère les données d'imitation et sert de référence dans le comparatif.

Grille par défaut = 28×28 (env 560×560, block 20). Requiert cols pair.
"""
from snake_game import Direction

CW = [Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP]   # sens horaire (cf. _move)
_DELTA_TO_DIR = {(1, 0): Direction.RIGHT, (-1, 0): Direction.LEFT,
                 (0, 1): Direction.DOWN, (0, -1): Direction.UP}


def build_order(cols, rows):
    """Ordre des cases formant un cycle hamiltonien (requiert cols pair).
    Colonne 0 = autoroute de retour (haut→bas) ; serpentin vertical sur les
    colonnes 1..cols-1 (rows 1..rows-1) ; retour final par la ligne du haut."""
    assert cols % 2 == 0, "cols doit être pair pour ce cycle"
    order = []
    for r in range(rows):                      # colonne 0, haut -> bas
        order.append((0, r))
    for c in range(1, cols):                   # serpentin sur les colonnes 1..cols-1 (rows 1..rows-1)
        rr = range(rows - 1, 0, -1) if c % 2 == 1 else range(1, rows)
        for r in rr:
            order.append((c, r))
    for c in range(cols - 1, 0, -1):           # retour par la row 0
        order.append((c, 0))
    return order


def _validate_cycle(order, cols, rows):
    assert len(order) == cols * rows, f"{len(order)} != {cols*rows}"
    assert len(set(order)) == len(order), "cases dupliquées"
    for i in range(len(order)):
        (c, r), (nc, nr) = order[i], order[(i + 1) % len(order)]
        assert abs(c - nc) + abs(r - nr) == 1, f"transition non adjacente {order[i]}->{(nc, nr)}"


def make_solver(cols=28, rows=28, block=20, validate=True):
    """Retourne (policy, order). policy(game) -> action one-hot [straight, right, left]."""
    order = build_order(cols, rows)
    if validate:
        _validate_cycle(order, cols, rows)
    nxt = {order[i]: order[(i + 1) % len(order)] for i in range(len(order))}

    def policy(game):
        c, r = game.head[0] // block, game.head[1] // block
        nc, nr = nxt[(c, r)]
        want = _DELTA_TO_DIR[(nc - c, nr - r)]
        delta = (CW.index(want) - CW.index(game.direction)) % 4
        if delta == 0:
            return [1, 0, 0]      # tout droit
        if delta == 1:
            return [0, 1, 0]      # tourne à droite
        if delta == 3:
            return [0, 0, 1]      # tourne à gauche
        raise ValueError(f"demi-tour impossible en {(c, r)} dir={game.direction}")

    return policy, order


if __name__ == "__main__":            # smoke : le solveur doit jouer sans mourir et remplir
    from snake_game import SnakeGameAI
    cols = rows = 28
    game = SnakeGameAI(w=cols * 20, h=rows * 20, block_size=20, headless=True, timeout_factor=10_000)
    policy, order = make_solver(cols, rows, 20)
    steps, done = 0, False
    while steps < 400_000 and not done and game.score < cols * rows - 3:
        _, done, _ = game.play_step(policy(game))
        steps += 1
    print(f"cycle {len(order)} cases · score={game.score} · steps={steps} · mort_prématurée={done}")
