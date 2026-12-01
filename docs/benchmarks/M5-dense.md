# M5 — Reconstruction dense : VRAM et temps en profils `full` et `degraded`

Mesures brutes : [`dense.json`](dense.json), produites par `tools/eval/dense.py` (commit `92bdb2b`).
Conditions : RTX 3060 Laptop 6 Go, Windows 11, COLMAP 3.11.1 CUDA (binaire officiel) et pycolmap 3.11.1.
Jeu synthétique M1b : 20 vues de 4032 × 3024 px par série, avec les sorties `ba`, `segment` et `scale` déjà
calculées. Pour chaque série, une passe photométrique puis une passe géométrique (`geom_consistency`), suivies
d'une fusion limitée aux masques objet. La VRAM correspond au pic d'occupation de la carte relevé par
`nvidia-smi` pendant COLMAP, moins l'occupation au lancement (1 183 Mo, bureau compris).

## Chaîne (`worker/snap2cad/steps/dense.py`)

1. Les images sont non distordues à partir de `sparse/` par pycolmap. Les wheels PyPI n'ont pas CUDA
   (`pycolmap.has_cuda == False`), donc PatchMatch et la fusion passent par le binaire COLMAP de même version,
   lancé dans son propre processus : aucun contexte CUDA n'est créé côté Python.
2. **Recadrage sur l'objet :** chaque vue est recadrée sur la boîte de son masque objet non distordu, avec une
   marge de 15 % du plus grand côté, et reçoit sa propre caméra sténopé. Les vues sources de chaque vue sont
   les 10 ou 20 vues qui partagent le plus de points `sparse/` avec elle.
3. La fusion est limitée aux masques objet non distordus. Elle produit `dense/fused.ply` en mm dans le repère
   monde de `scale.json`. Attributs : couleur, normale, `source` = 0 (mesuré), `n_views`, `tri_angle_deg` (plus
   grand angle entre les rayons des vues qui voient le point) et `confidence` (provisoire, voir plus bas).
4. Contrôle intégré : sur un tirage de 200 points, au moins 95 % doivent se projeter dans le recadrage des vues
   indiquées par `fused.ply.vis`. Ce contrôle valide l'ordre supposé des indices de vues, et il est passé sur
   les 4 essais.

| Profil | `max_image_size` | Vues sources | `num_samples` |
|---|---:|---:|---:|
| `full` (8 Go) | 3200 | 20 | 15 |
| `degraded` (6 Go) | 2400 | 10 | 15 |

`num_samples` = 10 a été essayé dans #122, puis écarté (voir « Pire cas et réglages »).

## Résultats

| Profil | Série | Pic VRAM | PatchMatch | Total | Points fusionnés | Pixels gardés | Vues/point (méd.) | Angle de triang. (méd.) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `degraded` | Pony (texturé) | 1 570 Mo | 1 930 s | 1 963 s | 474 513 | 30,6 % | 4 | 76,1° |
| `degraded` | Hammer `noir` | 1 682 Mo | 1 468 s | 1 496 s | 85 565 | 29,2 % | 3 | 69,5° |
| `full` | Pony (texturé) | 2 876 Mo | 1 638 s | 1 671 s | 541 171 | 30,6 % | 4 | 78,4° |
| `full` | Hammer `noir` | 2 667 Mo | 1 732 s | 1 758 s | 95 180 | 29,2 % | 3 | 76,4° |

La non-distorsion prend 4 à 5 s et la fusion 7 à 9 s. Presque tout le temps va à PatchMatch.

## Lecture

- **VRAM : les deux profils tiennent largement sur la 6 Go.** Le pic atteint 1,7 Go en `degraded` et 2,9 Go en
  `full`, pour un budget d'environ 4,7 Go sur cette carte (6 144 − 1 183 − 256 Mo). Sur ces séries, même le
  profil `full` passerait sur une carte de 6 Go.
- **Le recadrage est décisif.** Il ne garde que 29 à 31 % des pixels, alors que l'objet n'occupe qu'environ
  4,5 % de l'image : la boîte d'un objet allongé posé en biais est bien plus grande que l'objet. Sans
  recadrage, chaque vue serait traitée en 4019 × 3014 px.
- **Temps : 25 à 33 min par série de 20 vues**, soit 37 à 48 s par vue et par passe. Le profil `degraded` n'est
  pas plus rapide : le coût dépend surtout de `num_samples` et du nombre de pixels, et le plafond de 2400 px
  ne réduit que les plus grands recadrages. L'écart Pony `degraded` (1 930 s) / `full` (1 638 s) vient de la
  variabilité d'un GPU portable (fréquence, température), pas des réglages.
- **`full` donne +14 % de points sur Pony et +11 % sur Hammer**, grâce aux 20 vues sources et à la pleine
  résolution des recadrages de plus de 2400 px.
- **Noir mat : 5 à 6 fois moins de points** que sur l'objet texturé (85 à 95 k contre 475 à 541 k), avec
  3 vues par point en médiane. C'est attendu, et c'est l'objet de #53 (primitives sur les grandes faces noires).

## Limites et suites

- **Pire cas (objet plein cadre) et leviers de temps :** mesurés dans #122, voir « Pire cas et réglages ».
- **`confidence` est provisoire :** il vaut `min(n_views / 3, 1) × min(tri_angle_deg / 15°, 1)`, c'est-à-dire le
  critère de couverture du plan §4.4. Il sera remplacé par le σ_mvs étalonné de l'étape `uncertainty`
  (plan §4.5), qui part de `n_views` et `tri_angle_deg`.
- **Profil `full` mesuré sur une carte de 6 Go,** et non sur la RTX 4060 de 8 Go. Le pic en plein cadre
  (3,7 Go) laisse une large marge sous le budget de 8 Go.
- **Erreur de forme du nuage :** DTU et MobileBrick dans « Erreur de forme : DTU et MobileBrick (#56) » plus bas,
  synthétique dans `M5-cotes.md` (#57). OpenMVS pour Mac reste à brancher avec le portage Mac.

## Vues sans point partagé (#130)

Sur les objets noirs, `sparse` compte peu de points, et certaines vues n'en partagent aucun avec les autres.
`dense` écrivait alors une ligne de sources vide dans `patch-match.cfg`. COLMAP sautait cette ligne et
décalait la lecture, puis `patch_match_stereo` plantait (`0xC0000409`). Désormais, une telle vue prend comme
sources les `num_src_images` vues dont l'axe optique est le plus proche. Elle reste dans le dense et apparaît
dans les `checks` (`views_without_shared_points`, niveau warning).

Mesures du 2026-11-30, profil `degraded`, RTX 3060 Laptop 6 Go, `sparse` de `ba` (graine 0) :

| Série (`noir`) | Avant | Vues sans point partagé | Points | PatchMatch | Fusion |
|---|---|---|---|---|---|
| Ecoforms Plant Container | plantage | 7 / 20 | 14 199 | 935 s | 12 s |
| Shurtape Gaffers Tape | plantage | 4 / 20 | 25 865 | 1 519 s | 13 s |

Ces vues produisent-elles des cartes de profondeur utiles ? Ce n'est pas mesuré ici : la complétude relève
de #56 et #57.

## Pire cas et réglages (#122)

Mesures du 2026-11-30, RTX 3060 Laptop 6 Go (environ 1 Go occupé au lancement), série Pony
`base` sauf mention contraire. Commande : `tools.eval.dense` avec `--margin` et `--set` (entrées de
`dense.json` qui portent un champ `overrides`).

**Objet plein cadre.** Avec `--margin 10`, le recadrage couvre l'image entière (4032 × 3024 px), et le plafond
`max_image_size` s'applique. C'est le cas d'un objet qui remplit la photo.

| Profil | Image traitée | Pic VRAM | Total | Points | Vues/point (méd.) |
|---|---|---:|---:|---:|---:|
| `degraded` | 2400 × 1800 | 1 684 Mo | 1 626 s | 211 401 | 4 |
| `full` | 3200 × 2400 | 3 748 Mo | 3 453 s | 372 482 | 4 |

- **Les deux profils tiennent dans leur budget :** 1,7 Go pour 6 Go en `degraded`, et 3,7 Go pour 8 Go en
  `full`. Ce pic tient même sur cette carte de 6 Go (budget d'environ 4,8 Go).
- **Le coût est le temps, pas la VRAM :** 58 min en `full`, contre 21 min avec un recadrage sur l'objet.
- **Plafond de 2400 px en `degraded` : non levé.** Il tiendrait en VRAM, car le pic du profil `full` (3200 px,
  20 vues sources) majore celui de `degraded` à 3200 px. Mais il ne joue que pour les objets plein cadre, et
  y doublerait à peu près le temps. Sur un portable de 6 Go, on garde le temps. À revoir si la précision
  plein cadre (#56, #57) montre une perte due à la résolution.

**Réglages de PatchMatch** (profil `degraded`, recadrage sur l'objet, un seul paramètre changé à la fois) :

| Réglage | Pic VRAM | Total | Points | Vues/point (méd.) |
|---|---:|---:|---:|---:|
| référence (`num_iterations` 5, `num_samples` 15, 10 vues sources) | 1 630 Mo | 1 264 s | 474 514 | 4 |
| `num_iterations` = 3 | 1 395 Mo | 801 s (−37 %) | 433 975 (−8,5 %) | 4 |
| `num_samples` = 10 | 1 546 Mo | 908 s (−28 %) | 470 532 (−0,8 %) | 4 |
| 5 vues sources | 1 306 Mo | 1 047 s (−17 %) | 407 179 (−14 %) | 3 |

- **Points :** la référence redonne 474 514 points, contre 474 513 dans #52. Le nombre de points est donc
  reproductible.
- **Temps :** la référence prend 1 264 s, contre 1 963 s dans #52. Le temps varie d'un jour à l'autre sur ce
  GPU portable, donc les temps ne se comparent qu'entre mesures d'une même série de calculs.
- **`num_samples` = 10 :** le meilleur compromis sur Pony (−28 % de temps pour −0,8 % de points), essayé
  ci-dessous sur un objet noir.
- **Écartés :** `num_iterations` = 3 perd 8,5 % des points, et 5 vues sources en perdent 14 % (3 vues par
  point en médiane au lieu de 4).

**Profils avec `num_samples` = 10**, sur les deux séries de #52 :

| Profil | Série | Pic VRAM | Total | Points | Points avec 15 (#52) |
|---|---|---:|---:|---:|---:|
| `degraded` | Pony (texturé) | 1 616 Mo | 906 s | 470 546 | 474 513 (−0,8 %) |
| `degraded` | Hammer `noir` | 1 569 Mo | 964 s | 78 370 | 85 565 (−8,4 %) |
| `full` | Pony (texturé) | 2 895 Mo | 1 264 s | 537 314 | 541 171 (−0,7 %) |
| `full` | Hammer `noir` | 2 510 Mo | 1 335 s | 86 505 | 95 180 (−9,1 %) |

**Contrôle : la perte de Hammer `noir` vient bien de `num_samples`.** Hammer `degraded` relancé avec
`num_samples` = 15, dans le même état que l'essai à 10 :

| `num_samples` | Pic VRAM | Total | Points |
|---:|---:|---:|---:|
| 15 (contrôle) | 1 315 Mo | 1 301 s | 85 573 |
| 10 | 1 569 Mo | 964 s (−26 %) | 78 370 (−8,4 %) |

Le contrôle redonne les points de #52 (85 565) : le `sparse` n'a pas changé. Sur un objet texturé, 10
échantillons suffisent (−0,8 % de points). Sur un objet noir mat, où les points sont déjà 5 à 6 fois plus
rares, ils en coûtent 8,4 %.

**Décision : `num_samples` reste à 15 dans les deux profils.** Les objets noirs sont le cas difficile
(risque R1), et le gain d'environ 6 min par série ne compense pas la perte de points. Les profils sont donc
ceux de #52, et seul le pire cas plein cadre a été ajouté.

Commande de contrôle :
`uv run --project worker python -u -m tools.eval.dense Cole_Hardware_Hammer_Black__noir --profiles degraded --set num_samples=15`

**Temps par série (`num_samples` = 15) :** 21 à 22 min en `degraded` (Pony et Hammer, mesures de ce jour)
et 27 à 29 min en `full` (mesures de #52), avec un recadrage sur l'objet. Pour un objet plein cadre, compter
jusqu'à 27 min en `degraded` et 58 min en `full`.

## Erreur de forme : DTU et MobileBrick (#56)

Mesures du 2026-12-01 (commit `4bd731d`), RTX 3060 Laptop 6 Go, profil `degraded`. Données brutes :
[`dense_accuracy.json`](dense_accuracy.json). Commande :
`uv run --project worker python -u -m tools.eval.dense_accuracy --dtu-baselines`.

**Critères (plan §9.4) : non atteints.**
- **DTU, « comparable ou meilleure que notre référence COLMAP seule » :** comparable sur scan1 (0,641 contre
  0,624 mm), nettement moins bon sur scan6 (0,674 contre 0,528 mm). En moyenne : 0,657 contre 0,576 mm (+14 %).
- **MobileBrick, « F1 à 2,5 mm ≥ référence publiée » :** 63,2 % sur 5 séquences, contre 71,08 % publiés pour
  COLMAP. La précision est bonne (77 à 99 % à 2,5 mm). C'est le rappel qui manque (32 à 80 %).

### Méthode (`tools/eval/dense_accuracy.py`)

- **Séries :** les projets d'évaluation de M1 et M3 (`datasets/_eval/<scène>.s2c`, 20 vues réparties sur la
  série, `sparse/` de `ba`), copiés dans `datasets/_eval/dense_acc/`, puis `dense` en profil `degraded`.
  MobileBrick : les 5 premières séquences du split test par ordre alphabétique, sans choix sur les résultats.
- **Notre référence COLMAP seule (DTU) :** SfM COLMAP 3.11.1 par défaut (SIFT, caméra unique `SIMPLE_RADIAL`,
  appariement exhaustif, `mapper`) sur les mêmes 20 images, puis le même `dense`. Les 20 vues sont recalées
  dans les deux cas. Seul le `sparse/` change.
- **Masques :** DTU sans masque (masque plein), comme le protocole officiel, où `ObsMask` filtre la précision.
  MobileBrick avec les masques objet du jeu, pour isoler le dense du détourage (évalué en M2).
- **Alignement :** pas de pièce ni de carte sur ces jeux, donc le nuage (unités `sparse/`) est aligné sur la vérité
  terrain par une similitude d'Umeyama sur les centres des caméras (résidu médian 0,8 à 1,0 mm sur DTU, 1,3 à
  2,6 mm sur MobileBrick). On mesure la forme, pas l'échelle (M4). L'erreur d'alignement entre dans la mesure,
  de la même façon pour Snap2CAD et pour COLMAP seul.
- **DTU :** portage Python de `PointCompareMain.m` et `ComputeStat_web.m` (code officiel du SampleSet) :
  sous-échantillonnage à 0,2 mm (`reducePts_haa`), précision = distance nuage → vérité terrain des points dans
  `ObsMask`, complétude = distance vérité terrain → nuage des points au-dessus du plan du sol, distances
  ≥ 20 mm écartées. Moyennes en mm.
- **MobileBrick :** `evaluations/evaluate_3d.py` du dépôt officiel, avec un nuage à la place du mesh : ICP
  point-à-point à 20 mm (10 itérations, gardé si fitness > 0,99, ce qui a été le cas pour les 5 séquences),
  nuage limité au volume de visibilité (voxel le plus proche), 100 000 points tirés au hasard dans le nuage et
  100 000 points Poisson sur le mesh de vérité terrain. Précision et rappel à 0,5 / 1 / 2,5 / 5 mm, chanfrein =
  somme des deux distances moyennes.
- **Contrôle du portage DTU :** les nuages des trois méthodes de l'article DTU, fournis avec le SampleSet,
  repassés dans la même fonction (tableau plus bas). Le classement attendu est retrouvé : Tola la plus précise,
  Camp la plus complète, et les écarts restent sous le millimètre. Tests unitaires des métriques dans
  `worker/tests/test_eval.py` (plan décalé de 0,5 mm, nuage décalé de 1 mm, volume de visibilité).

### DTU (mm, plus bas = meilleur)

| Scan | `sparse/` | Précision | Complétude | Globale | Préc. (méd.) | Compl. (méd.) | Points | Dense |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Snap2CAD (`ba`) | 0,518 | 0,764 | **0,641** | 0,469 | 0,748 | 1 080 958 | 772 s |
| 1 | COLMAP seul | 0,519 | 0,729 | **0,624** | 0,476 | 0,715 | 1 039 469 | 849 s |
| 6 | Snap2CAD (`ba`) | 0,511 | 0,837 | **0,674** | 0,394 | 0,673 | 1 109 873 | 877 s |
| 6 | COLMAP seul | 0,386 | 0,671 | **0,528** | 0,300 | 0,539 | 1 090 042 | 885 s |

Globale = moyenne de la précision et de la complétude. SfM COLMAP : 13 à 14 s. Pic VRAM du dense : 817 à 900 Mo.

**Méthodes de l'article DTU (contrôle du portage, nuages fournis, 49 vues ou plus) :**

| Scan | Méthode | Précision | Complétude | Globale |
|---|---|---:|---:|---:|
| 1 | Furu | 0,345 | 0,407 | 0,376 |
| 1 | Tola | 0,223 | 0,453 | 0,338 |
| 1 | Camp | 0,504 | 0,178 | 0,341 |
| 6 | Furu | 0,389 | 0,515 | 0,452 |
| 6 | Tola | 0,267 | 0,614 | 0,440 |
| 6 | Camp | 0,648 | 0,262 | 0,455 |

### MobileBrick (F1 en %, plus haut = meilleur)

| Séquence | Préc. 2,5 | Rappel 2,5 | F1 0,5 | F1 1 | **F1 2,5** | F1 5 | Chanfrein | Résidu caméras | Dense |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| aston | 93,5 | 39,0 | 11,1 | 29,1 | **55,0** | 72,3 | 7,86 mm | 1,50 mm | 689 s |
| audi | 99,5 | 80,1 | 39,9 | 66,9 | **88,7** | 96,8 | 2,26 mm | 2,00 mm | 341 s |
| beetles | 94,3 | 52,4 | 10,7 | 32,3 | **67,4** | 87,3 | 4,85 mm | 1,38 mm | 557 s |
| big_ben | 77,3 | 32,1 | 2,0 | 11,6 | **45,3** | 71,5 | 11,37 mm | 2,55 mm | 819 s |
| boat | 92,9 | 43,7 | 11,2 | 29,4 | **59,4** | 75,8 | 6,81 mm | 1,28 mm | 586 s |
| **Moyenne** | | | 15,0 | 33,8 | **63,2** | 80,7 | 6,63 mm | | |
| COLMAP, article (18 séq.) | 74,89 | 68,20 | | | **71,08** | 88,71 | 5,26 mm | | |
| NeuS, article (18 séq.) | 77,35 | 70,85 | | | **73,74** | 89,30 | 4,74 mm | | |

Référence publiée : MobileBrick, Li et al., CVPR 2023 (arXiv 2303.01932v2), tableau 2. Pic VRAM du dense :
410 à 1 040 Mo.

### Lecture

- **DTU scan6 : l'écart vient du `sparse/`, pas du dense.** Le dense est le même, et les nuages ont la même taille.
  Pourtant, les poses de `ba` sont plus proches de la vérité terrain (rotation médiane 0,17° contre 0,64° pour
  COLMAP seul). Une piste : sur ces images rectifiées (distorsion nulle), `ba` estime une distorsion radiale
  k = 0,025 à 0,033, contre 0,010 à 0,011 pour COLMAP. Une erreur d'intrinsèques déforme les cartes de
  profondeur sans gêner l'alignement des centres. Ce n'est pas démontré ici. Suite : #137.
- **MobileBrick : le rappel limite le F1.** La précision à 2,5 mm (93 % en médiane) dépasse celle de COLMAP
  dans l'article (74,89 %), mais le rappel (44 % en médiane) est très en dessous (68,20 %). Le jeu fournit 43 à
  134 images par séquence (78 en moyenne), et l'article ne dit pas en prendre moins. Nous en prenons 20, ce qui
  laisse des parties peu vues. Le chanfrein somme les deux directions, si bien que ces trous le dégradent aussi.
  Suite : #138.
- **Précision fine faible à 0,5 et 1 mm sur MobileBrick (F1 de 15 et 34 %).** Le résidu d'alignement des caméras
  (1,3 à 2,6 mm) est du même ordre que ces seuils. L'ICP ne corrige que le déplacement rigide, pas l'échelle.
  big_ben, le résidu le plus fort (2,55 mm), a la précision la plus basse. Sur un projet réel, l'échelle vient de
  la pièce ou de la carte (M4), et non de cet alignement.
- **Comparaison avec l'article :** 5 séquences sur 18 et 20 vues par séquence. L'écart à 71,08 % est trop
  grand (−7,9 points) pour venir seulement du choix des séquences, mais il faudrait les 18 séquences pour le
  chiffrer exactement.
