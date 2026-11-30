# M5 — Primitives sur les zones comblées du maillage (#53)

Mesures du 2026-11-30, commit `ecfd70a`, RTX 3060 Laptop 6 Go. Données brutes dans `primitives.json`.
Commande : `uv run --project worker python -u -m tools.eval.primitives [série ...]`.

## Chaîne (`worker/snap2cad/steps/mesh.py`, `worker/snap2cad/geometry/primitives.py`)

1. **Zones :** composantes connexes des sommets `généré` (`source=1`, membrane Poisson loin du nuage) d'au
   moins `min_region` = 50 sommets.
2. **Appui :** les `support_k` = 8 points du nuage dense les plus proches de chaque sommet de la zone.
3. **Ajustement :** RANSAC plan et cylindre avec contrôle des normales (30°), puis moindres carrés sur les
   inliers. On retient jusqu'à `max_primitives` primitives par zone, chacune avec au moins `min_support` = 30
   points à moins de `fit_tol_spacing` = 2 espacements du nuage. Un cylindre n'est retenu que s'il fait 10 %
   mieux qu'un plan et que ses inliers forment un seul arc.
4. **Garde-fous :**
   - **Couverture :** les primitives doivent expliquer au moins 80 % des points d'appui, sinon la zone est une
     forme libre et reste inchangée.
   - **Vote :** chaque sommet suit la primitive qui porte la majorité de ses points d'appui, et reste à moins
     de 15 espacements d'elle.
   - **Interpolation seule :** dans le repère de la primitive, ses points d'appui doivent entourer le sommet,
     sans secteur vide de plus de 150°.
5. **Sortie :** les sommets retenus sont projetés sur leur primitive et étiquetés `source=2` (mesuré-ajusté).
   Chaque primitive porte son σ, l'écart quadratique moyen de ses points d'appui. L'étape est désactivée par
   défaut (`fit_primitives = False`), voir la lecture.

**Évaluation.** Le maillage est d'abord produit sans primitives, puis `fit_primitives` est appliqué à ce même
maillage. On compare ainsi les mêmes sommets avant ajustement (membrane Poisson) et après (projetés).

La vérité terrain est le mesh de la série synthétique, ramené dans le repère du projet en deux temps :
1. Umeyama sur les centres des caméras ;
2. ICP point-à-plan des sommets mesurés, pour retirer l'erreur de pose résiduelle.

Les écarts sont les distances à la surface de vérité terrain, en mm.

## Résultats

Écarts p50 / p90 en mm. « Ajustés avant » et « ajustés après » portent sur les mêmes sommets.

**Réglage par défaut (`max_primitives` = 3)**

| Série | Comblé | Ajusté / comblé | Primitives | Mesurés | Ajustés avant | Ajustés après | Comblé restant | Ajustement |
|---|---|---|---|---|---|---|---|---|
| Ecoforms `noir` | 51,2 % | 0 % | 0 | 2,20 / 5,04 | — | — | 2,97 / 13,0 | 0,9 s |
| Shurtape `noir` | 50,3 % | 0 % | 0 | 0,22 / 0,60 | — | — | 0,70 / 3,84 | 1,7 s |
| Hammer `noir` | 31,4 % | 1,1 % | 6 plans | 0,34 / 1,08 | 0,23 / 0,88 | 0,09 / 1,21 | 0,65 / 5,59 | 4,0 s |
| Pony `base` (texturé) | 11,0 % | 4,6 % | 26 plans | 0,13 / 0,46 | 0,13 / 0,32 | 0,13 / 0,23 | 0,34 / 1,21 | 15,7 s |

**`max_primitives` = 10**

| Série | Ajusté / comblé | Primitives | Ajustés avant | Ajustés après | Ajustement |
|---|---|---|---|---|---|
| Ecoforms `noir` | 10,9 % | 6 | 4,91 / 8,01 | 4,80 / 7,50 | 2,1 s |
| Shurtape `noir` | 0 % | 0 | — | — | 3,8 s |
| Hammer `noir` | 1,5 % | 11 | 0,28 / 0,86 | 0,17 / 1,12 | 8,2 s |
| Pony `base` | 11,5 % | 40 | 0,16 / 0,66 | 0,11 / 0,40 | 20,5 s |

## Lecture

**Le critère de #53 n'est pas atteint : les trous des grandes faces noires ne sont pas comblés.** Sur
Ecoforms et Shurtape `noir`, les séries visées, aucune primitive n'est posée avec le réglage par défaut.

**Cause.** Sur ces objets noirs, le comblé n'est pas fait de trous séparés. Il forme une seule zone d'un seul
tenant, qui couvre la moitié du maillage :
- Ecoforms : 29 557 sommets, appuyés sur 7 066 points ;
- Shurtape : 33 997 sommets, appuyés sur 9 171 points.

Les points d'appui de cette zone font le tour de l'objet. Trois primitives en expliquent 53 % sur Ecoforms et
34 % sur Shurtape, sous le seuil de 80 %, et la zone est écartée comme forme libre. Sur Shurtape, les deux
cylindres du rouleau sont en plus rejetés par le contrôle d'arc. Leurs inliers forment plusieurs bandes, car
seules les parties texturées du rouleau ont donné des points.

**Avec 10 primitives,** Ecoforms passe le seuil et 10,9 % du comblé est ajusté, mais le gain est
négligeable : p50 de 4,91 à 4,80 mm. Sur cette série, même les sommets mesurés sont à 2,2–2,5 mm de la
vérité terrain. La reconstruction est trop imprécise pour juger les primitives, et l'écart mesuré varie
d'une exécution à l'autre (2,20 contre 2,47 mm), car Poisson et l'ICP ne sont pas déterministes.

**Sur les petits trous,** quand il y a des primitives :
- **Hammer :** le p50 baisse (0,23 → 0,09 mm), mais le p90 monte (0,88 → 1,21 mm). Le marteau est une forme
  libre, et quelques plans locaux y sont posés à tort.
- **Pony `base` :** sur cet objet texturé à faces planes, l'ajustement améliore le p90 (0,32 → 0,23 mm avec
  3 primitives, 0,66 → 0,40 mm avec 10). C'est le seul gain net mesuré.

**Décision :** `fit_primitives` reste désactivé par défaut. Le gain n'est démontré que sur des petits trous
d'objets texturés, pas sur les grandes faces noires visées par le plan (risque R1).

## Limites et suites

- **Découpage des grandes zones :** il faut découper la zone comblée en faces avant l'ajustement, par exemple
  par croissance de région sur les normales du nuage, au lieu d'exiger que quelques primitives expliquent
  toute la zone. C'est la condition pour traiter les grandes faces noires (#132).
- **Précision d'Ecoforms `noir` :** sur cette série, les sommets mesurés sont à 2,2 mm de la vérité terrain,
  contre 0,22 mm sur Shurtape. Le `sparse` est faible, et 7 vues sur 20 n'ont aucun point partagé (#130).
  Cette série ne peut pas servir à juger les primitives tant que les poses ne sont pas meilleures.
- **σ par primitive :** c'est l'écart quadratique moyen des points d'appui, en unités du nuage. Il n'est pas
  encore étalonné contre la vérité terrain ; cela relève de l'étape `uncertainty` (plan §4.5).
