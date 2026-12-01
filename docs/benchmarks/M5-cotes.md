# M5 — Critère de cote sur le synthétique (#57)

Mesures du 2026-12-01, RTX 3060 Laptop 6 Go, 8 séries synthétiques M1b. Données brutes dans `cotes.json`.
Commande : `uv run --project worker python -u -m tools.eval.cotes [série ...]`.

**Critère (plan §9.4) : erreur de cote P90 ≤ 0,5 mm. Non atteint : P90 = 12,5 mm sur 24 cotes** (8,4 mm sans la
série où la reconstruction a échoué). La cause principale n'est pas la précision de la surface : ce sont les
parties de l'objet qui manquent dans le mesh, puis l'erreur d'échelle (0,5 à 1,8 % selon la série).

## Méthode (`tools/eval/cotes.py`)

- **Cotes :** les trois cotes hors-tout de l'objet (`overall_mm` de `scene.json`), dans son repère (z vertical).
  Le synthétique ne fournit pas d'autres cotes (diamètres, entraxes) : elles restent à annoter.
- **Côté mesh :** étendue des seuls sommets `mesuré` (`source` = 0), car une zone générée ne sert jamais à une
  cote (plan §2).
- **Recalage sans échelle :** déplacement d'Umeyama sur les centres des caméras (`sparse` puis
  `world_from_sparse`), puis ICP rigide point-à-plan sur le mesh du modèle. Une similitude corrigerait l'erreur
  d'échelle du projet, qu'on veut justement garder dans la cote.
- **Contrôle :** le hors-tout du modèle, recalculé dans le repère objet, doit redonner `overall_mm` à 0,01 mm près
  (assertion dans l'outil).
- **Diagnostics :**
  - **Échelle :** facteur de la similitude des centres des caméras projet → modèle. Il est donné ici en erreur
    relative du projet (positive : le projet est trop grand).
  - **Partie couverte :** hors-tout du modèle réduit à sa surface située à moins de 3 mm d'un sommet mesuré.
    Un écart entre cette valeur et la cote vraie signale une partie manquante, pas une erreur de surface.

**Réglages de `dense` :** profil `degraded` (`num_samples` = 15) pour toutes les séries, sauf Pony `base` (profil
`full`, `num_samples` = 10, reste des essais de #122). Ecoforms et Shurtape `noir` ont été calculées avec le
correctif de #130, qui n'est pas encore dans `main` (PR #131). Sans lui, `dense` plante sur ces deux séries.

## Résultats

Erreur = cote du mesh − cote vraie, en mm. « Manquant » = cote vraie − hors-tout de la partie couverte.

| Série | Échelle | Mesuré | x : vrai / erreur / manquant | y : vrai / erreur / manquant | z : vrai / erreur / manquant |
|---|---:|---:|---|---|---|
| Hammer `base` | +1,67 % | 70 % | 291,7 / −8,42 / 11,9 | 60,0 / −2,70 / 2,5 | 96,1 / +0,35 / 0,4 |
| Mug `base` | +0,01 % | 79 % | 165,7 / −4,65 / 3,2 | 125,5 / −0,08 / 1,1 | 94,8 / −15,49 / 13,9 |
| Ecoforms `base` | +0,83 % | 28 % | 199,8 / +0,37 / 0,2 | 199,7 / +5,76 / 0,2 | 282,7 / **−247,96** / 248,7 |
| Shurtape `base` | +1,14 % | 80 % | 153,6 / +0,50 / 0,9 | 152,8 / +0,97 / 0,2 | 50,8 / −0,40 / 0,6 |
| Pony `base` | +0,06 % | 89 % | 202,2 / −1,25 / 0,3 | 172,8 / −0,05 / 0,0 | 27,4 / −0,13 / 0,5 |
| Hammer `noir` | −0,59 % | 69 % | 291,7 / −14,32 / 11,4 | 60,0 / −4,17 / 2,5 | 96,1 / +1,04 / 11,7 |
| Ecoforms `noir` | +0,52 % | 49 % | 199,8 / −1,76 / 0,2 | 199,7 / +1,88 / 0,1 | 282,7 / +2,89 / 1,4 |
| Shurtape `noir` | −1,83 % | 50 % | 153,6 / −2,05 / 1,0 | 152,8 / −8,23 / 5,3 | 50,8 / −0,38 / 0,0 |

| Ensemble | Cotes | P50 | P90 | Max |
|---|---:|---:|---:|---:|
| Toutes les séries | 24 | 1,82 | 12,55 | 247,96 |
| Sans Ecoforms `base` | 21 | 1,76 | 8,42 | 15,49 |
| Séries `base` sans Ecoforms | 12 | 0,74 | 8,04 | 15,49 |
| Séries `noir` | 9 | 2,05 | 9,45 | 14,32 |
| Cotes entièrement couvertes (manquant < 1 mm) | 12 | 0,45 | 1,87 | 5,76 |

## Lecture

- **Parties manquantes : c'est la première cause.** Le manche du marteau (11 à 12 mm manquants en `base` comme en
  `noir`) et la hauteur du mug (14 mm) ne sont pas dans le mesh. La cote est alors fausse d'autant, quelle que
  soit la précision du reste.
- **Ecoforms `base` : la reconstruction a échoué.** Le pot turquoise uni ne donne que 9 524 points denses, et
  18 vues sur 20 seulement entrent dans le dense. Seuls les 35 mm du bas forment un mesh mesuré (28 % des sommets), le
  reste est généré par Poisson. Ce défaut de `dense` sort de #57 : voir #135.
- **Même entièrement couvertes, les cotes ne tiennent pas 0,5 mm :** P90 = 1,87 mm sur les 12 cotes concernées.
  L'erreur d'échelle du projet, de 0,5 à 1,8 % sur 6 des 8 séries, suffit à l'expliquer sur des objets de
  150 à 290 mm : 1 % donne 1,5 à 2,9 mm.
- **Le meilleur cas est conforme :** Pony `base`, objet texturé avec une échelle juste à 0,06 %, a deux cotes sur
  trois sous 0,5 mm (−0,05 et −0,13 mm). Sa longueur perd 1,25 mm, dont 0,3 mm de bout manquant.
- **Retirer l'erreur d'échelle des caméras n'améliore rien :** sur les cotes couvertes, le P90 passe de 1,87 à
  2,64 mm (`error_scale_removed_mm` dans `cotes.json`). L'échelle mesurée sur les caméras n'est donc pas celle de
  l'objet à mieux que 1 % près, et ne peut pas servir de correction.

## Suites

- **Échelle :** la pièce seule ne tient pas 0,5 mm (décision M4). Avec des cotes au pied à coulisse, le recalage
  par 2 cotes est l'objet de M7 (#67 et #68, cible P90 ≤ 0,2 mm). Ce critère de M5 ne pourra être tenu qu'avec ce
  recalage, ou avec la carte quand elle est visible.
- **Complétude :** une cote ne vaut que si ses deux extrémités sont mesurées. L'étape `measure` (M7) devra refuser
  une cote dont une extrémité est générée, et la couverture (M6) devra signaler les extrémités manquantes.
- **Autres cotes :** diamètres et entraxes ne sont pas annotés sur le synthétique. Le hors-tout est la cote la plus
  sensible aux bouts manquants, ce qui rend ce résultat pessimiste.

## Ouverture des exports

- **Fusion 360 :** STEP, STL et OBJ s'ouvrent à la bonne échelle (Pony, Hammer), voir
  [M5-export.md](M5-export.md#ouverture-dans-fusion-360).
- **FreeCAD :** non vérifié, car il n'est pas installé sur ce poste. La relecture du STEP par OCCT, le noyau de
  FreeCAD, en est un indice (M5-export.md).
