# M0 — VGGT : VRAM et temps selon le nombre d'images

Mesures brutes : [`vggt.json`](vggt.json), produites par `tools/bench_vggt.py`.
Conditions : VGGT-1B, agrégateur en bf16 (poids convertis), têtes en fp32 (elles tournent hors autocast en amont), torch 2.7.1+cu128, Windows 11. Temps = une passe avant, sans chargement ni prétraitement.

## Règle de budget (révisée sur la RTX 4060)

**Sous Windows, le pic alloué ne suffit pas.** Avec le pilote WDDM, `cudaMalloc` n'échoue pas quand la VRAM est pleine : il déborde en mémoire partagée. L'allocateur de torch ne libère son cache qu'après un échec d'allocation, il ne le rend donc jamais. La mémoire **réservée** dépasse alors la VRAM physique alors que l'alloué paraît tenir. Rien ne plante, mais tout ralentit ×2 à ×3, avec des temps erratiques.

Mesures sur la 4060, DTU scan1, modèle complet, sans plafond :

| N | alloué | réservé | temps sans plafond | temps avec plafond |
|---:|---:|---:|---:|---:|
| 8 | 5 164 Mo | 8 034 Mo | 2,4 s | 1,9 s |
| 24 | 5 796 Mo | 9 078 Mo | 21 à 30 s | 7,4 s |
| 32 | 6 109 Mo | 8 860 Mo | 27 à 57 s | 11,2 s |

`max_split_size_mb` et `garbage_collection_threshold` aggravent la situation, et `expandable_segments` n'existe pas sous Windows.

**Parade (`device.cap_cuda_memory`, appelé par `device.detect`) :** chaque processus plafonne sa VRAM à *min(libre selon CUDA, total − occupé selon `nvidia-smi`) − 256 Mo* (`torch.cuda.set_per_process_memory_fraction`). Sous WDDM, `torch.cuda.mem_get_info` décompte une réserve du système mais pas la VRAM des autres processus (#119) : `nvidia-smi` ajoute le bureau, le navigateur ou une autre étape GPU. Le contexte CUDA du processus est décompté par les deux. L'allocateur vide son cache au lieu de déborder, et un vrai dépassement devient une `OutOfMemoryError` explicite. Le banc applique ce plafond : un N « tient » s'il passe sans OOM. Il mesure aussi le même modèle que l'étape `poses_init` (sans tête de points ni de suivi).

## RTX 4060 8 Go (profil `full`)

Écran branché sur la carte : environ 1,1 Go déjà pris au lancement (bureau et contexte CUDA), soit un plafond de **6 851 Mo** (bureau léger, ~400 Mo dans `nvidia-smi`).

| N images | kitchen 518×350 : temps | alloué | réservé | DTU scan1 518×392 : temps | alloué | réservé |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 0,8 s | 3 623 Mo | 5 020 Mo | 0,9 s | 3 730 Mo | 5 346 Mo |
| 8 | 1,7 s | 4 544 Mo | 6 508 Mo | 1,8 s | 4 771 Mo | 6 146 Mo |
| 12 | 2,8 s | 4 672 Mo | 6 732 Mo | 2,8 s | 4 909 Mo | 6 402 Mo |
| 16 | 3,7 s | 4 804 Mo | 6 284 Mo | 4,4 s | 5 058 Mo | 6 618 Mo |
| 20 | 5,1 s | 4 931 Mo | 6 494 Mo | 5,5 s | 5 199 Mo | 6 408 Mo |
| 24 | — | — | — | 7,6 s | 5 353 Mo | 6 670 Mo |
| 25 | 6,9 s | 5 097 Mo | 6 802 Mo | — | — | — |
| 28 | — | — | — | 9,3 s | 5 491 Mo | 6 476 Mo |
| 32 | — | — | — | 10,7 s | 5 641 Mo | 6 590 Mo |
| 36 | — | — | — | 12,8 s | 5 781 Mo | 6 420 Mo |
| 40 | — | — | — | OOM | | |

Le plafond suit l'occupation du bureau, qui varie de 400 à 850 Mo selon les applications ouvertes. Avec un plafond réduit de 400 Mo (6 451 Mo), N = 28 passe (9 s, 6 256 Mo réservés) et N = 32 tombe en OOM.

**N₈ = 28** pour des photos 4:3. C'est la valeur qui tient même avec un bureau chargé ; on atteint 36 avec un bureau léger.

Observations :
- Avec le plafond, le temps croît presque linéairement : ~0,35 s par image au-delà de 8. Le « ~N² » vu sur la 3060 venait surtout du débordement en mémoire partagée.
- L'OOM arrive avant que l'alloué n'atteigne le plafond (N = 40 : ~5,9 Go alloués pour 6,85 Go de plafond). La fragmentation de l'allocateur coûte 0,6 à 1 Go.

## RTX 3060 Laptop 6 Go (profil `degraded`) — remesuré sous le plafond (#117)

Mesures du 2026-11-29, DTU scan1 518×392, plafond **4 874 Mo** (`budget_mb` de [`vggt.json`](vggt.json), entrées
`dtu_scan1` et `dtu_scan1_bureau_1go`), bureau à 575–750 Mio dans `nvidia-smi`.

**Avant correction** (code `main` : têtes de points et de suivi chargées puis retirées, tête de profondeur par paquets
de 8) : N = 4 passe (0,9 s, 3 730 Mo alloués, 4 604 Mo réservés), **N = 8 tombe en OOM**. Les 20 vues de M1 à M3 ne
passaient qu'en débordant en mémoire partagée, avant le plafond, puis étaient resservies par le cache (#115).

**Correction** (`snap2cad/models/vggt.py`, `poses_init.DEPTH_CHUNK`) :
- les têtes de points et de suivi ne sont plus construites ni chargées (`VGGT(enable_point=False, enable_track=False)`) :
  2 684 Mo de poids sur le GPU au lieu de ~3,2 Go ;
- en profil `degraded`, la tête de profondeur traite les vues **par paquets de 2** au lieu de 8 (`full` garde 8).

Essai des tailles de paquet (même plafond, sans les têtes inutiles) :

| N | paquets de 8 | paquets de 4 | paquets de 2 | paquets de 1 |
|---:|---:|---:|---:|---:|
| 8 | OOM | 2,0 s · 3 878 Mo | 2,0 s · 3 535 Mo | 2,8 s · 3 438 Mo |
| 12 | | 3,2 s · 4 053 Mo | 3,4 s · 3 712 Mo | 4,6 s · 3 613 Mo |
| 16 | | 4,7 s · 4 212 Mo | 5,1 s · 3 871 Mo | 7,4 s · 3 832 Mo |
| 20 | | 6,4 s · 4 374 Mo | 7,2 s · 4 117 Mo | 10,5 s · 4 117 Mo |
| 24 | | OOM | 10,1 s · 4 408 Mo | 13,4 s · 4 408 Mo |
| 28 | | | OOM | OOM |

(temps · alloué). À partir de 20 vues, le pic vient de l'agrégateur : des paquets de 1 n'apportent plus rien et coûtent
45 % de temps. Les paquets de 2 laissent ~750 Mo de marge à 20 vues, les paquets de 4 seulement 500 Mo.

Banc `tools/bench_vggt.py` avec la correction :

| N images | DTU scan1 : temps | alloué | réservé | bureau ~1 Go : temps | alloué | réservé |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 1,0 s | 3 385 Mo | 4 140 Mo | — | — | — |
| 8 | 2,2 s | 3 535 Mo | 4 194 Mo | — | — | — |
| 12 | 3,9 s | 3 681 Mo | 4 512 Mo | — | — | — |
| 16 | 6,5 s | 3 824 Mo | 4 584 Mo | 5,4 s | 3 824 Mo | 4 584 Mo |
| 20 | 10,1 s | 4 056 Mo | 4 694 Mo | 8,4 s | 4 056 Mo | 4 694 Mo |
| 24 | 13,2 s | 4 329 Mo | 4 792 Mo | 12,6 s | 4 329 Mo | 4 792 Mo |
| 28 | 17,6 s | 4 598 Mo | 4 790 Mo | — | — | — |

« Bureau ~1 Go » : un second processus tient 330 Mo, soit 1 013 à 1 027 Mio occupés dans `nvidia-smi`. N = 28 est passé
dans le banc mais est tombé en OOM dans l'essai des paquets : c'est la limite, pas une valeur sûre.

**N₆ = 20** est confirmé, avec ~800 Mo de marge sur l'alloué.

**Exactitude.** `pose_enc` est identique au bit près quelle que soit la taille des paquets. La profondeur diffère au plus de
5·10⁻⁴ et la confiance de 0,07 à 0,10 entre des paquets de 8 et de 2 ou 1 (4 vues). Cet écart vient du choix des noyaux
cuDNN selon la taille du lot. Recalcul de `poses_init` à 20 vues sur `dtu:1`, `mobilebrick:aston` et
`synth:Cole_Hardware_Hammer_Black__base` (dernière entrée de [`poses.json`](poses.json)) : rotations, centres et focales
**identiques** aux poses en cache, pic de 4 054 à 4 178 Mo, étape complète en 15,5 à 18,0 s au lieu de 23,8 à 33,8 s.

**Autres processus (#119).** Sous WDDM, `torch.cuda.mem_get_info` rend 5 130 Mo libres, qu'un autre processus tienne
1,5 Go ou rien. Avant #119, le plafond restait donc à 4 874 Mo quelle que soit l'occupation de la carte. Il prend
maintenant le plus petit de ce que voit CUDA et de *total − occupé* selon `nvidia-smi` (même carte, désignée par son UUID) :

| VRAM occupée ailleurs (`nvidia-smi` avant lancement) | plafond avant #119 | plafond après #119 | banc après #119 |
|---|---:|---:|---|
| ~560–670 Mio (bureau seul) | 4 874 Mo | 4 874 Mo (CUDA plus petit) | 20 vues 6,5 s, 24 vues 8,4 s, 28 vues 10,9 s |
| ~930–980 Mio (bureau + 330 Mo tenus) | 4 874 Mo | 4 810 à 4 854 Mo | 20 vues 6,8 à 8,2 s ; 24 vues 18,8 à 40,4 s (débordement partiel) |
| ~2 270 Mio (bureau + 1,5 Go tenus) | 4 874 Mo | 3 520 Mo | OOM dès 4 vues, au lieu d'un débordement en mémoire partagée |

Tant que les autres processus occupent moins de ~1,1 Go, le plafond ne change pas : la réserve que CUDA décompte
(~1 Go sur cette carte) reste la plus contraignante. Au-delà, il baisse de ce qu'ils occupent. Près de la limite (24 vues
avec ~1 Go occupé), la marge de 256 Mo ne suffit pas toujours à éviter un débordement partiel. N₆ = 20 garde ~650 Mo de
marge sur l'alloué et n'est pas concerné.

Mesures d'avant le plafond (modèle complet, budget théorique 5 632 Mo comparé au seul alloué, réservé non relevé) :

| N images | kitchen 518×350 : temps | alloué | DTU scan1 518×392 : temps | alloué |
|---:|---:|---:|---:|---:|
| 4 | 1,2 s | 4 010 Mo | 1,4 s | 4 117 Mo |
| 8 | 4,3 s | 4 936 Mo | 5,5 s | 5 164 Mo |
| 12 | 7,0 s | 5 070 Mo | 9,8 s | 5 309 Mo |
| 16 | 10,0 s | 5 219 Mo | 13,1 s | 5 477 Mo |
| 20 | 14,7 s | 5 351 Mo | 21,2 s | 5 622 Mo |
| 24 | — | — | 30,2 s | 5 796 Mo ✗ |
| 25 | 26,4 s | 5 535 Mo | — | — |

Observations communes :
- ~3,2 Go de poids en VRAM avec toutes les têtes (agrégateur bf16 1,8 Go + têtes fp32 1,4 Go), 2,7 Go avec les seules têtes caméra et profondeur (#117). Avec des paquets de 8, le saut entre 4 et 8 images vient de la tête DPT.
- Au-delà de 8 images, ~35 Mo alloués par image.
- Pas de FlashAttention dans torch pour Windows : SDPA utilise le noyau « memory-efficient ». Linux devrait être plus rapide.
- Pistes si N ne suffit pas : passer les têtes en bf16 (~0,7 Go gagnés), à valider en précision. Sinon traitement par lots + ajustement global (plan R5).

## Précision bf16 vs fp32 (4 images kitchen)

Écart moyen entre notre chargement bf16 et la recette amont (poids fp32 + autocast bf16) : poses 1,6·10⁻⁴ (encodage ~0,4), profondeur 0,3 % relatif. Négligeable pour des poses initiales, affinées ensuite par l'ajustement de faisceaux.
