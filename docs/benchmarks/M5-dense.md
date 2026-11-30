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
- **Hors périmètre :** la précision et la complétude du nuage (DTU, MobileBrick, synthétique) relèvent de #56
  et #57. OpenMVS pour Mac reste à brancher avec le portage Mac.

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
