# M5 — Maillage : temps, taille et écart au nuage dense

Mesures brutes : [`mesh.json`](mesh.json), produites par `tools/eval/mesh.py` (commit `8974312`, orientation de #124 comprise ;
entrée précédente : `3d6b7a1`, sans orientation).
Conditions : Windows 11, processeur Intel 12e génération (16 fils), Open3D 0.19.0, sur CPU uniquement.
Entrées : les `dense/fused.ply` de [M5-dense](M5-dense.md), en mm. Pony vient du profil `degraded` (474 484 points),
Hammer `noir` du profil `full` (95 180 points).

## Chaîne (`worker/snap2cad/steps/mesh.py`)

1. **Poisson criblé** (Open3D, profondeur 10) sur le nuage, avec les normales de la fusion COLMAP.
2. **Élagage par densité :** les 2 % de sommets de plus faible densité Poisson sont retirés. Sans cela, Poisson
   tend une membrane jusqu'au cadre de l'octree autour d'un objet vu d'un seul côté (constaté sur les deux
   séries : une nappe de la taille du cadre entoure l'objet).
3. **Nettoyage :** composantes de moins de 2 % des triangles de la plus grande, puis arêtes non-manifold. Le Poisson
   d'Open3D en laisse 176 (Pony) à 235 (Hammer), soit des arêtes partagées par plus de 2 triangles, que les
   exports ne supportent pas.
4. **Orientation** (#124) : Poisson laisse quelques régions retournées (3 arêtes incohérentes sur Pony, 16 sur
   Hammer). Un parcours en largeur du graphe des faces (scipy) rend chaque face cohérente avec ses voisines,
   puis chaque composante est tournée vers l'extérieur par un vote de ses faces contre les normales du nuage.
   Il arrive que Poisson produise une région non orientable (un cycle impair, comme un ruban de Möbius : 11
   arêtes en conflit sur 1 passage de Hammer sur 3) ; les deux faces de chaque arête encore en conflit sont
   alors retirées, ce qui ouvre un petit trou.
5. **Fermeture optionnelle** (`closed`) : les trous d'au plus 100 arêtes sont bouchés par un éventail autour du
   barycentre de leur bord, après l'orientation pour que l'éventail suive le sens de ses voisines. Le bord est
   parcouru de préférence dans le sens des faces, et un sommet pincé donne deux boucles. Les plus grands trous
   restent ouverts, avec l'avertissement `mesh_open`.
6. **Attributs par sommet** (plan §5.2), repris du point du nuage le plus proche : couleur, `source`,
   `confidence`, `n_views` et `tri_angle_deg`. Un sommet situé à plus de 3 fois l'espacement médian du nuage
   n'est pas mesuré : il reçoit `source` = 1 (généré) et `confidence` = 0.
7. Sortie : `mesh.ply` (PLY binaire, sommets puis faces), lisible par trimesh.

## Résultats

| Série | `closed` | Temps (sans orientation) | Sommets | Triangles | Espacement du nuage | Écart sommet → nuage (méd. / P90) | Sommets `généré` | Orientation cohérente | Étanche |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| Pony (texturé) | non | 14,5 s (10,9 s) | 476 237 | 950 480 | 0,115 mm | 0,10 / 0,37 mm | 11,0 % | oui (avant : non) | non |
| Hammer `noir` | non | 4,5 s (3,8 s) | 140 061 | 279 548 | 0,154 mm | 0,24 / 1,73 mm | 31,4 % | oui (avant : non) | non |
| Pony (texturé) | oui | 15,0 s (11,6 s) | 476 253 | 950 570 | 0,115 mm | 0,10 / 0,37 mm | 11,0 % | oui (avant : non) | non (`mesh_open`) |
| Hammer `noir` | oui | 4,5 s (3,9 s) | 140 089 | 279 745 | 0,154 mm | 0,24 / 1,73 mm | 31,4 % | oui (avant : non) | non (`mesh_open`) |

Avec la fermeture, 16 trous sont bouchés sur Pony et 26 sur Hammer, soit un sommet ajouté par trou.

## Lecture

- **Temps négligeable** devant la reconstruction dense : 4 à 15 s, contre 25 à 33 min pour PatchMatch.
  L'orientation ajoute 0,7 s (Hammer) à 3,6 s (Pony), sous la limite de 10 s fixée par #124 : 1,4 s de
  parcours sur Pony, le reste pour la recherche des normales du nuage.
- **Pony :** le mesh suit le nuage (écart médian 0,10 mm, de l'ordre de l'espacement des points). Les 11 % de
  sommets `généré` forment des liserés au bord des zones mesurées et sur les faces vues de biais.
- **Hammer `noir` : près d'un tiers de la surface n'est pas mesurée.** Le nuage est 5 fois plus clairsemé, et
  Poisson y interpole des nappes, marquées `généré` (P90 de l'écart : 1,7 mm). C'est le cas que doivent traiter
  les primitives (#53) et la complétion.
- **Aucun mesh n'est étanche, même avec la fermeture.** Le dessous de l'objet posé sur la table n'est jamais
  vu. Le grand trou qui en résulte n'est pas bouché, car un éventail sur un bord non convexe (le C de la
  pince) donnerait des faces qui se croisent. Essai écarté : garder la surface Poisson entière donne bien un
  mesh étanche, mais il enveloppe l'objet d'une nappe de la taille du cadre (volume de Hammer : 1 186 cm³).
- **Orientation (#124) : cohérente sur les 4 cas**, et sur 10 passages répétés (Hammer ouvert × 5, Hammer
  fermé × 3, Pony fermé × 2). `trimesh.repair.fix_winding` faisait le même travail en 57 s sur Pony. Une
  fois orientées, 99,7 % des faces de Pony suivent la normale du point du nuage le plus proche (95,5 % sur
  Hammer, dont les normales sont plus bruitées). Il faut compter sur cette sortie pour l'export (#55).
- Les comptes de triangles varient de quelques unités d'un passage à l'autre (Poisson multifil d'Open3D).

## Limites

- **Écart au nuage, pas à la vérité terrain.** La précision et la complétude par rapport au modèle (DTU,
  MobileBrick, synthétique) relèvent de #56 et #57.
- **Seuils non étalonnés :** la densité (2 %), le seuil `généré` (3 × espacement) et la taille des trous
  bouchés (100 arêtes) sont des choix raisonnables, pas des valeurs mesurées. Le seuil `généré` décide quels
  sommets seront exclus des cotes (plan §4.5). Il sera à revoir avec l'étape `uncertainty`.
- Ball-pivoting (pymeshlab) n'est pas branché : l'issue demandait Poisson ou ball-pivoting.
