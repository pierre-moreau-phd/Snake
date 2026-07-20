# Script vidéo — Snake : « À quoi sert (vraiment) une IA ? »

> **Format** : longue ~6-8 min → on en extrait des shorts. **SANS voix** (cartons façon MathMotion + musique + sound design). Fond noir vectoriel + le jeu. Ton : *The Great Review* × *Code BH* (essai pour penser, comparatif pour montrer).
> **⚠️ Texte OPTIONNEL — variante à tester (décision 2026-07-17)** : partir sur le **son pur** façon « 15 Sorting Algorithms » (sonification : pomme = note, remplissage = montée) + comparatif visuel, **sans texte**. Se juge sur le rendu. Le son pur porte le *QUOI* (satisfying, universel → idéal shorts) mais pas le *POURQUOI* (la thèse « la vue décide ») → le script narratif ci-dessous = **filet** si le propos ne passe pas muet ; sinon 2-3 cartons clés aux seules révélations.
> **Pilote du format « comparatif d'IA »** (plusieurs IA/algos au même jeu, décliné multi-jeux — cf. mémoire).
> **Thèse / fil rouge** : ce qui décide la performance d'une IA, ce n'est pas sa puissance — c'est **ce qu'on lui donne à VOIR**. (Cousin de Breakout features vs pixels.)
> **Honnêteté** : le timeout anti-boucle est un artefact d'entraînement (on évalue sans) ; l'algo parfait est lent (vrai défaut) ; l'imitation garde une fragilité résiduelle.

## Chiffres vérifiés (comparatif juste = vrai Snake, timeout relâché, même règle pour tous)
| Politique | Score | Fin |
|---|---|---|
| **Algo parfait** (hamiltonien) | **remplit (781)** | ne meurt **jamais** |
| **Imitation QUI VOIT** (+position) | **remplit (781)** | fragilité résiduelle (~2/11 configs déraillent) |
| Imitation AVEUGLE (11 bits) | 53 | collision |
| RL / DQN (ton agent, meilleur = gen 50) | ~42 · pic 105 | collision |

## COLD OPEN (0-12 s)
- **Visuel** : l'algo parfait qui **remplit la grille**, hypnotique (satisfying façon « 15 Sorting Algorithms »).
- **Cartons** : « Cette façon de jouer à Snake est **imbattable**. » → « Et il n'y a **aucune intelligence artificielle** derrière. »
- 🎬 **Short #0**.

## ACTE 1 — « Pas besoin d'IA » (l'algo parfait)
- Le **cycle hamiltonien** : il visite chaque case, ne se mord jamais, remplit la grille → **imbattable**. Quelques lignes de code, zéro apprentissage.
- **Nugget bonus honnête** : ce jeu ne pouvait même pas être *gagné* — un **bug** (placement de pomme récursif) plantait dès que la grille se remplissait. Il a fallu le corriger pour que l'algo aille au bout. *« Personne n'avait jamais fini ce Snake. »*
- **Défaut** : il est **lent** (~400 pas par pomme, il fait tout le tour). Carton : « Imbattable. Mais bête. Et lent. »

## ACTE 2 — « Alors on met une IA » (le RL)
- Mon **DQN** (l'agent de l'épisode Snake précédent) apprend par essai-erreur.
- Résultat : **~42** (meilleur run 105). Il joue… mais il **meurt**. Il ne s'approche même pas d'un algo de 10 lignes.
- **Nugget cocasse (vérifié)** : le DQN était **meilleur après 50 parties qu'après 10 000** (gen 50 : 42/105 ; gen 10 000 : 34/56) — plus on l'entraîne, pire c'est (instabilité du RL). Carton possible : *« Je l'ai entraîné 200× plus longtemps. Il est devenu moins bon. »*
- Carton : « L'IA "intelligente" fait **moins bien** qu'un algo bête. »

## ACTE 3 — « Pourquoi ? » — la révélation de la VUE  · CŒUR
- Question : l'IA est-elle *bête*, ou est-ce qu'elle ne **voit** pas assez ?
- Test : on lui fait **copier l'algo parfait** (imitation / behavior cloning).
  - **Avec la vue du DQN (11 infos locales)** : elle imite le maître à **98 % de précision**… et fait quand même **53** (elle craque). *Copier un maître parfait ne suffit pas.*
  - On lui donne **une seule chose de plus : sa POSITION** dans la grille (+2 chiffres). → elle **reproduit le maître et remplit la grille (781)**.
- **RÉVÉLATION (carton)** : *« Ce n'était pas la puissance de l'IA. C'était ce qu'elle voyait. »* Même algo, même entraînement — juste la bonne vue → parfaite.
- **Nuance honnête** : même en voyant, l'imitation garde une **fragilité** (elle *mémorise* sans *comprendre* → déraille sur de rares situations jamais vues). C'est exactement ce que le RL apprend à gérer (ses propres erreurs) et que l'imitation pure ne gère pas.

## CLÔTURE
- « Alors, a-t-on besoin d'une IA pour Snake ? **Non** — un algo bête est imbattable. »
- « Et le jour où on en met une, ce qui décide, ce n'est ni sa taille ni sa puissance : **c'est ce qu'on lui donne à voir**. »
- Ouverture série : « Et sur d'autres jeux ? » → renvoie au format comparatif.

## COMPARATIF VISUEL (à rendre)
- Les **4 politiques** (parfait / RL / aveugle / voit) jouant **côte à côte** (split-screen), même départ → on voit en direct qui remplit, qui meurt. Satisfaisant + pédagogique (façon Code BH).
- Pipeline : générer **un Episode JSON par politique** (via un clone de `record_evaluation_episode`, en branchant chaque politique), puis `render_episode.py` (1080×1920) / `render_multi.py` (split-screen).
- ⚠️ Le solveur & le BC-rich remplissent → épisodes **longs** ; prévoir un time-lapse / accéléré pour le rendu.

## SHORTS extractibles
- **#0** l'algo parfait remplit la grille (cold open, satisfying).
- **#1** « J'ai mis une IA sur Snake. Elle fait pire qu'un algo de 10 lignes. »
- **#2** « La même IA + juste sa position → imbattable. » (la vue décide)
- **#3** le comparatif 4-en-1.

## DÉCISIONS / RESTE
- Rendre le comparatif (générer 4 Episodes + split-screen ; gérer le solveur qui n'a pas de réseau → q_values/activations factices ou masquées).
- Musique (montée sur le remplissage, **drop** sur la révélation « la vue »).
- Cartons FR (dupliquer EN).
- Point-témoin « sans voix » (comme Breakout) avant de figer.
