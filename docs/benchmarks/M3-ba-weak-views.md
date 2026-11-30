# M3 — `ba` sur les vues faiblement reliées : repli sur les centres VGGT (#100)

Mesures brutes : [`poses.json`](poses.json), deux dernières entrées du 2026-11-29 (champ `commit` : `ed70954`, base de
la branche, plus les modifications de `worker/snap2cad/steps/ba.py` décrites ici). Entrée « avant » : même code avec le repli
désactivé (`prior_sigma` = 0), ce qui équivaut à `ba` de #97. Entrée « après » : repli activé. Toutes deux sont produites par
`python -m tools.eval.poses synth:<série> ×30 dtu:1 dtu:6 mobilebrick:<séquence> ×18 --ba --resume`, sur les
**mêmes suivis** VGGSfM (désormais en cache, voir plus bas). RTX 3060 Laptop (6 Go), Windows 11, 20 vues.

Le tracker n'est pas déterministe (tirage aléatoire des points de requête). Les suivis recalculés ici ne sont pas ceux
de [M3-ba-synth](M3-ba-synth.md), d'où des chiffres « avant » un peu différents : `Caddy__incomplete` 29,2 mm
(17,0 mm dans #97), `Caddy__noir` 12,5 mm (8,6 mm). Depuis #113, la graine du tirage est fixée
(`track_seed`) : voir [Reproductibilité des suivis](#reproductibilité-des-suivis-113).

## Cause

Sur les 4 séries fausses, `ba` s'éloigne nettement de VGGT, qui reste juste à environ 1° et 2 % près :

- `Ecoforms__noir`, `Shurtape__noir` : des vues gardent 0 à 6 observations après filtrage. Leur rotation n'est plus
  contrainte et dérive jusqu'à 18°, ce qui fausse le recalage de toute la série.
- `Caddy__incomplete` : deux groupes de vues de part et d'autre du secteur sans photo sont mal raccordés.
- `Caddy__noir` : biais uniforme de rotation.

## Correction (`worker/snap2cad/steps/ba.py`)

1. **Contrôle de dérive.** Après l'ajustement habituel, `ba` mesure l'écart à VGGT de chaque vue, au changement de repère
   près :
   - rotation : `rotation_gap`, déjà utilisé dans #97 ;
   - centre : `center_gap`, une similitude d'Umeyama suivie du résidu, exprimé en fraction de la distance caméra-scène.
2. **Repli.** Si le P90 de l'écart de rotation dépasse 3° (`max_vggt_gap_deg`), ou si celui des centres dépasse 10 %
   (`max_center_gap`), l'ajustement est refait depuis les poses VGGT avec :
   - un **a priori de position** sur chaque centre VGGT (`pycolmap.create_pose_prior_bundle_adjuster`), d'écart type
     0,5 % de la distance caméra-scène (`prior_sigma`) ;
   - la **pose VGGT figée** pour les vues qui ont moins de 50 observations (`min_observations`), puisque l'a priori ne
     contraint pas leur rotation.

   Le repli ajoute l'avertissement **`pose_priors`** (« poses retenues par l'estimation initiale, précision réduite »).
3. **Cache des suivis** : `ba_tracks.npz` à la racine du projet, avec une clé calculée sur les images, les prédictions VGGT,
   les paramètres du tracker et le modèle. Un changement des seuls paramètres d'ajustement ne relance plus le suivi :
   **24 s au lieu de 214 s** par série synthétique (médiane), 157 s au lieu de 682 s sur DTU. Ce cache est aussi la
   base de l'ajout incrémental de photos (M6).
4. `ba_report.json` contient deux nouveaux champs : `vggt_center_gap` (global et par image), et `drift_without_priors` avec
   `pose_priors`.

### Pourquoi un repli et pas un a priori permanent

Sur les 30 séries et à suivis égaux (centres, médiane en mm), l'a priori appliqué à toutes les séries corrige les séries
fausses mais tire les séries justes vers les centres VGGT, qui sont faux de 5 à 16 mm sur ce jeu :

| Série | Sans a priori | σ 0,25 % partout | σ 0,5 % partout | Repli σ 0,5 % (retenu) |
|---|---:|---:|---:|---:|
| `Logitech__noref` | 3,69 | 9,97 | 8,44 | **3,69** |
| `Teapot__base` | 4,70 | 9,01 | 6,17 | **4,70** |
| `Ecoforms__base` | 2,88 | 8,20 | 4,51 | **2,88** |
| `Ecoforms__noir` | 30,2 | 6,03 | 5,23 | **5,40** |
| `Caddy__noir` | 12,5 | 3,19 | 5,41 | **5,42** |
| `Caddy__incomplete` | 29,2 | 2,41 | 2,81 | **2,80** |

Aucune de ces dégradations n'est signalée par un contrôle. Essais préliminaires sur 6 séries, σ = 1 / 2 / 5 % : un
σ plus large corrige moins (σ = 5 % : `Caddy__incomplete` 8,9 mm, non signalé). Figer les vues faibles ramène l'écart de rotation P90
d'`Ecoforms__noir` de 9,5° à 0,9°.

### Seuils du repli (écarts mesurés sans a priori)

| | Séries justes (25) | Séries déclenchées |
|---|---:|---:|
| Écart de rotation, P90 | ≤ 2,7° | 3,0° (`Logitech__noir`), 3,9°, 5,9°, 9,1°, 15,6° |
| Écart des centres, P90 | ≤ 8,3 % (`Pony__incomplete`) | 5,4 % à 19,6 % |

L'écart des centres ne sépare pas les séries : `Caddy__noir` (5,4 %) est sous des séries justes. Le seuil de 10 % ne
sert que de filet de sécurité pour le cas de #97, où `Caddy__incomplete` gardait ses rotations justes (1,5°) avec des
groupes mal raccordés. Ici, cette série dépasse les deux seuils (5,9°, 12,7 %). La marge est étroite (8,3 % contre
12,7 %), à réétalonner sur photos réelles. `Logitech__noir` (3,79 mm, juste) se déclenche de peu (3,04°) et y gagne
(3,17 mm).

## Résultats sur les 30 séries synthétiques

| Erreur médiane des centres de caméra | Avant | Après |
|---|---:|---:|
| < 2 mm | 19 | 19 |
| 2 à 5 mm | 7 | **9** |
| 5 à 10 mm | 0 | 2 (signalées `pose_priors`) |
| ≥ 10 mm | 4 | **0** |

**Critère (#100) atteint** : 28 séries sur 30 ont une erreur médiane des centres < 5 mm. Les 2 autres,
`Ecoforms__noir` (5,40 mm) et `Caddy__noir` (5,42 mm), sont signalées par `pose_priors` (et `weak_views` pour la
première). Médianes sur le jeu inchangées : rotation 0,285°, reprojection 0,65 px. Les 25 séries sans repli gardent
exactement les mêmes erreurs.

Séries où le repli se déclenche (P90 des écarts à VGGT mesurés avant le repli) :

| Série | Centres (mm) | Rotation (°) | Écart rot. P90 | Écart centres P90 | Reproj. (px) | Contrôles après |
|---|---:|---:|---:|---:|---:|---|
| `Ecoforms__noir` | 30,24 → **5,40** | 2,48 → **0,99** | 9,1° | 19,2 % | 0,55 | weak_views, pose_priors |
| `Shurtape__noir` | 12,63 → **3,26** | 5,61 → **0,98** | 15,6° | 19,6 % | 0,64 | weak_views, pose_drift, focal_mismatch, pose_priors |
| `Caddy__noir` | 12,45 → **5,42** | 2,81 → **1,41** | 3,9° | 5,4 % | 0,51 | pose_priors |
| `Caddy__incomplete` | 29,19 → **2,80** | 5,68 → **0,54** | 5,9° | 12,7 % | 0,48 | pose_priors |
| `Logitech__noir` | 3,79 → **3,17** | 0,63 → **0,72** | 3,0° | 6,1 % | 0,68 | pose_priors |

Les poses du repli restent moins précises que celles d'une série bien reliée (rotation de 0,5 à 1,4°, contre 0,3° en
médiane) : d'où l'avertissement plutôt qu'un résultat silencieux.

## DTU et MobileBrick (non-régression)

Le repli ne se déclenche sur aucune des 20 scènes. Le pire écart de rotation P90 est de 0,6° sur DTU et 1,9° sur
MobileBrick, et le pire écart des centres P90 de 0,8 % sur DTU et 2,8 % sur MobileBrick, loin des seuils.
Résultats strictement identiques avant et après :

| Dataset | Rotation médiane | Reprojection médiane (pire) | Centres (médiane) |
|---|---:|---:|---:|
| DTU (scans 1, 6) | 0,160° | 0,46 px (0,47) | 0,78 mm |
| MobileBrick (18 séquences) | 0,358° | 0,61 px (0,72) | 1,60 mm |

Mêmes valeurs que dans [M3-ba-synth](M3-ba-synth.md) (0,161° et 0,356°) aux variations du tracker près. `castle` reste faux (4,88°)
sans être signalé : `ba` y reste proche de VGGT, faux lui aussi.

## Limites et suites

- Non mesuré ici : l'effet sur l'étape `scale` (`tools.eval.scale`) des 5 séries qui passent par le repli.
- Seuils étalonnés sur le seul synthétique. `pose_priors` sur photos réelles reste à observer pendant la validation réelle
  (#58).
- L'option « plus de points de requête près des vues faibles » (`query_frame_num`) n'a pas été essayée : le tracker choisit
  lui-même ses images de requête, et le repli suffit au critère.

## Vérification du cache (#115)

Avant #115, la clé de cache d'une étape ne changeait pas avec son code (`version("snap2cad")` reste la même entre deux
commits). Nous avons comparé, scène par scène, les 8 entrées de [`poses.json`](poses.json) pour savoir ce que
`--resume` a resservi.

| Étape | Entrées concernées | Constat | Conséquence |
|---|---|---|---|
| `ba` | 2 à 7 (`9c83678` → `ed70954`) | 0 résultat identique d'une entrée à l'autre, temps tous différents | recalculé à chaque mesure : chiffres valides |
| `poses_init` | 4 à 7 (`33ec18e`, `ed70954`) | `time_s` identique au centième pour les 50 scènes ; DTU et MobileBrick viennent du calcul du 2026-11-15 (`9c83678`) | sorties VGGT resservies |

Depuis le calcul en cache, une seule modification touche le code de `poses_init` : `aabadd5`, qui ajoute le plafond VRAM
par processus et `MAX_IMAGES["full"]` = 28. Elle ne change pas le calcul à 20 vues. Les poses VGGT et les entrées de `ba`
restent donc valides. En revanche, les `time_s` VGGT des entrées 4 à 7 sont des copies d'une mesure sans plafond.

**Relance sur projets existants** (code #115, `--resume`, `dtu:1 mobilebrick:aston synth:Cole_Hardware_Hammer_Black__base`).
La nouvelle clé ignore bien le cache : `poses_init` recharge VGGT. Il échoue ensuite dès `dtu:1` en
`torch.OutOfMemoryError` : 4,76 Gio sont autorisés par le plafond, avec ~0,8 Go occupé par le bureau. La comparaison
directe des poses n'a donc pas pu être refaite. Rien n'a été ajouté à `poses.json`. Le problème est suivi par #117
(N₆ à remesurer sous le plafond).

## Reproductibilité des suivis (#113)

Le tracker VGGSfM tire ses points de requête au hasard (`torch.randperm`, `_forward_on_query` de
`vggt/dependency/track_predict.py`). `ba` fixe désormais la graine juste avant `predict_tracks`
(`torch.manual_seed(track_seed)`, paramètre `track_seed` = 0 de `ba.PARAMS`, dans la clé du cache `ba_tracks.npz`),
sans modifier `third_party/vggt`.

**Critère.** Deux exécutions de `ba` sans cache (`ba_tracks.npz` et entrée `ba` de `project.json` supprimés) sur
`Caddy__noir`, mêmes entrées : les deux `ba_report.json` ne diffèrent que par les deux durées (`tracks` 142,6 / 153,6 s,
`ba` 22,7 / 23,9 s). Aucune autre source d'aléa n'apparaît (calcul CUDA du tracker, ajustement pycolmap).
Test GPU : `test_ba_tracks_reproducible` (`worker/tests/test_tracks.py`), même graine → suivis identiques, autre graine →
autres suivis.

**Dispersion due au tirage.** Trois graines (0, 1, 2) sur les 4 séries de #100, mêmes poses VGGT (en cache, identiques à
celles de #100) : `python -m tools.eval.poses synth:<série> ×4 --ba --resume --track-seed <g>`, trois dernières entrées
de [`poses.json`](poses.json) (commit `503beef`), RTX 3060 Laptop (6 Go), 20 vues. Centres : erreur médiane en mm ;
rotation : médiane / max en degrés ; « repli » : `pose_priors` déclenché.

| Série | VGGT | #100 (tirage libre) | graine 0 | graine 1 | graine 2 | Écart max − min des centres |
|---|---:|---:|---:|---:|---:|---:|
| `Ecoforms__noir` | 7,87 | 5,40 | 5,20 · 1,07 / 1,2° · repli | 5,35 · 1,02 / 1,3° · repli | 4,92 · 0,79 / 1,4° · repli | 0,43 |
| `Shurtape__noir` | 7,91 | 3,26 | 4,82 · 0,94 / 11,3° · repli | 4,76 · 0,94 / 7,7° · repli | 4,32 · 1,14 / 4,0° · repli | 0,50 |
| `Caddy__incomplete` | 5,31 | 2,80 | 2,32 · 0,37 / 1,3° | 1,79 · 0,45 / 1,0° · repli | 2,29 · 0,73 / 1,5° · repli | 0,53 |
| `Caddy__noir` | 4,62 | 5,42 | 5,82 · 1,18 / 2,5° | 6,76 · 1,15 / 2,0° · repli | 7,28 · 1,93 / 3,1° | 1,46 |

Contrôles signalés : `weak_views` sur `Ecoforms__noir` et `Shurtape__noir` à chaque graine (et `Caddy__incomplete`
graine 0) ; `pose_drift` sur `Shurtape__noir` graines 0 et 1 ; `focal_mismatch` sur `Shurtape__noir` à chaque graine.

**Lecture.**
- Le tirage déplace l'erreur des centres de 0,4 à 0,5 mm sur trois séries, de 1,5 mm sur `Caddy__noir`, et la rotation
  médiane jusqu'à 0,8°. C'est bien moins que l'écart 17,0 / 29,2 mm de #97 et #100, mesuré sans repli : le repli de
  #100 rend `ba` peu sensible au tirage quand il se déclenche.
- Le tirage décide en revanche du **déclenchement du repli** près des seuils : 2 graines sur 3 pour `Caddy__incomplete`,
  1 sur 3 pour `Caddy__noir`. Une comparaison entre deux versions de `ba` doit donc se faire à graine égale, ou sur
  plusieurs graines.
- `Caddy__noir` reste moins bon après `ba` que VGGT seul (5,8 à 7,3 mm contre 4,6 mm) pour les trois graines, et au-delà
  du critère de #100 (< 5 mm), sans être signalé pour les graines 0 et 2. Hors périmètre de #113 : suivi dans #128.
