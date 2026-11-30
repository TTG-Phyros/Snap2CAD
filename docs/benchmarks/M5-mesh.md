# M5 — Maillage : temps, taille et écart au nuage dense

Mesures brutes : [`mesh.json`](mesh.json), produites par `tools/eval/mesh.py` (commit `3d6b7a1`).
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
4. **Fermeture optionnelle** (`closed`) : les trous d'au plus 100 arêtes sont bouchés par un éventail autour du
   barycentre de leur bord. Les bords sont parcourus sans tenir compte de leur sens, parce que Poisson laisse
   quelques voisins d'orientation inversée, et un sommet pincé donne deux boucles. Les plus grands trous restent
   ouverts, avec l'avertissement `mesh_open`.
5. **Attributs par sommet** (plan §5.2), repris du point du nuage le plus proche : couleur, `source`,
   `confidence`, `n_views` et `tri_angle_deg`. Un sommet situé à plus de 3 fois l'espacement médian du nuage
   n'est pas mesuré : il reçoit `source` = 1 (généré) et `confidence` = 0.
6. Sortie : `mesh.ply` (PLY binaire, sommets puis faces), lisible par trimesh.

## Résultats

| Série | `closed` | Temps | Sommets | Triangles | Espacement du nuage | Écart sommet → nuage (méd. / P90) | Sommets `généré` | Étanche |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Pony (texturé) | non | 10,9 s | 476 237 | 950 478 | 0,115 mm | 0,10 / 0,37 mm | 11,0 % | non |
| Hammer `noir` | non | 3,8 s | 140 061 | 279 552 | 0,154 mm | 0,24 / 1,73 mm | 31,4 % | non |
| Pony (texturé) | oui | 11,6 s | 476 253 | 950 572 | 0,115 mm | 0,10 / 0,37 mm | 11,0 % | non (`mesh_open`) |
| Hammer `noir` | oui | 3,9 s | 140 087 | 279 739 | 0,154 mm | 0,24 / 1,73 mm | 31,4 % | non (`mesh_open`) |

Avec la fermeture, 16 trous sont bouchés sur Pony et 26 sur Hammer, soit un sommet ajouté par trou.

## Lecture

- **Temps négligeable** devant la reconstruction dense : 4 à 12 s, contre 25 à 33 min pour PatchMatch.
- **Pony :** le mesh suit le nuage (écart médian 0,10 mm, de l'ordre de l'espacement des points). Les 11 % de
  sommets `généré` forment des liserés au bord des zones mesurées et sur les faces vues de biais.
- **Hammer `noir` : près d'un tiers de la surface n'est pas mesurée.** Le nuage est 5 fois plus clairsemé, et
  Poisson y interpole des nappes, marquées `généré` (P90 de l'écart : 1,7 mm). C'est le cas que doivent traiter
  les primitives (#53) et la complétion.
- **Aucun mesh n'est étanche, même avec la fermeture.** Le dessous de l'objet posé sur la table n'est jamais
  vu. Le grand trou qui en résulte n'est pas bouché, car un éventail sur un bord non convexe (le C de la
  pince) donnerait des faces qui se croisent. Essai écarté : garder la surface Poisson entière donne bien un
  mesh étanche, mais il enveloppe l'objet d'une nappe de la taille du cadre (volume de Hammer : 1 186 cm³).
- **Orientation :** quelques régions restent retournées (3 arêtes incohérentes sur Pony, 16 sur Hammer, voir
  `winding_consistent`). `trimesh.repair.fix_winding` les corrige, mais en 57 s sur Pony. C'est l'objet de #124,
  à régler avant l'export (#55), là où l'orientation compte (STL, STEP cousu).
- Les comptes de triangles varient de quelques unités d'un passage à l'autre (Poisson multifil d'Open3D).

## Limites

- **Écart au nuage, pas à la vérité terrain.** La précision et la complétude par rapport au modèle (DTU,
  MobileBrick, synthétique) relèvent de #56 et #57.
- **Seuils non étalonnés :** la densité (2 %), le seuil `généré` (3 × espacement) et la taille des trous
  bouchés (100 arêtes) sont des choix raisonnables, pas des valeurs mesurées. Le seuil `généré` décide quels
  sommets seront exclus des cotes (plan §4.5). Il sera à revoir avec l'étape `uncertainty`.
- Ball-pivoting (pymeshlab) n'est pas branché : l'issue demandait Poisson ou ball-pivoting.
