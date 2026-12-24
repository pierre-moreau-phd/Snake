# 🐍 Snake : un algo bête bat 3 IA

Quatre façons de jouer à Snake sur la même grille 28×28 — un algorithme sans aucune IA, un agent Deep Q-Learning et deux réseaux qui imitent l'algorithme — pour montrer que ce qui décide la performance d'une IA, c'est surtout ce qu'on lui donne à voir.

![Partie de Snake : le serpent vert file vers la pomme jaune sur une grille sombre et s'allonge à chaque pomme mangée](docs/demo.gif)

## Résultat

Partie filmée pour la vidéo (4 politiques en parallèle, graine 7, mêmes règles pour toutes) :

| Politique | Ce qu'elle voit | Score |
|---|---|---|
| Algo parfait : cycle hamiltonien, aucun apprentissage | sa position dans un cycle fixe | **696**, encore en vie |
| IA qui copie l'algo **en se voyant** (imitation) | 11 bits + position de la tête | **600**, encore en vie |
| IA qui apprend seule (Deep Q-Learning, 50 parties) | 11 bits | meurt à 76 |
| IA qui copie l'algo **sans se voir** (imitation) | 11 bits | meurt à 55 |

*11 bits = danger devant / à droite / à gauche, direction actuelle, côté de la pomme.*

- L'algo est imbattable mais lent : il suit son cycle sans viser la pomme. Laissé jouer jusqu'au bout, il remplit la grille (781 points).
- L'imitation « aveugle » reproduit les choix de l'algo à 98 % et meurt quand même : avec 11 bits, des situations différentes se ressemblent. Ajouter la position (2 nombres) suffit à remplir la grille, avec encore quelques déraillages sur des situations jamais vues.
- Le DQN était meilleur après 50 parties qu'après 10 000 (42 contre 34 de moyenne) : une instabilité classique de l'apprentissage par renforcement.

Détails et chiffres du comparatif : [docs/script-video.md](docs/script-video.md).

## Lancer

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python gui.py      # entraînement DQN en direct : jeu, réseau de neurones et courbe des scores
python solver.py   # l'algo parfait remplit la grille (≈ 1 s)
```

Les trois modèles filmés sont versionnés (`runs/main/models/gen_000050.pth`, `runs/bc_basic.pth`, `runs/bc_rich.pth`, ~18 Ko chacun) : les deux dernières commandes ci-dessous retrouvent les chiffres du comparatif sans réentraîner. Pour tout refaire depuis zéro (sorties dans `runs/`) :

```bash
python train_headless.py --generations 10000 --milestones 50 10000 --output-dir runs/main  # DQN, long (≈ 10 h au run d'origine), non seedé
python generate_data.py basic && python generate_data.py rich   # démonstrations de l'algo parfait
python train_bc.py basic && python train_bc.py rich             # imitation : vue 11 bits / vue + position
python eval_fair.py                                             # tableau des scores
python multi_hetero_eval.py --max-frames 150000 --output runs/compare/hetero.json
python render_multi.py runs/compare/hetero.json -o runs/compare/comparatif.mp4  # écran partagé 2×2, nécessite ffmpeg
```

## Structure

- `snake_game.py` : moteur du jeu, avec un mode sans affichage pour l'entraînement
- `agent.py`, `model.py` : agent DQN (mémoire de rejeu, ε-greedy) et réseau 11 → 256 → 3
- `solver.py` : l'algo parfait (cycle hamiltonien)
- `views.py` : les deux vues données aux IA (11 bits, ou 11 bits + position)
- `generate_data.py`, `train_bc.py` : imitation de l'algo (behavior cloning)
- `eval_fair.py`, `multi_hetero_eval.py` : comparatifs
- `gui.py` : interface d'entraînement en direct
- `render_*.py`, `build_*.py`, `sonify.py`, `add_*.py`, `narration*.py`, `polish_video.py` : production vidéo (rendu 1080×1920, cartons, son)
- `docs/` : script de la vidéo, guide d'enregistrement

## Technologies

Python, PyTorch, pygame-ce, NumPy, matplotlib ; ffmpeg pour le rendu vidéo.

## Crédits

Aucun asset tiers dans le dépôt : graphismes dessinés avec pygame, musique et sons synthétisés par le code. La narration optionnelle (`narration*.py`, `tts_samples.py`) utilise le modèle Coqui XTTS-v2, non inclus, téléchargé à part sous sa propre licence. Code sous licence MIT (voir `LICENSE`).

---

Projet de Pierre Moreau — https://pierre-moreau-phd.github.io/CV/
