# M5 — Exports : temps, tailles et relecture (STL, OBJ, PLY, GLB, STEP facetté)

Mesures brutes : [`export.json`](export.json), produites par `tools/eval/export.py` (commit `2c03f6a`).
Conditions : Windows 11, processeur Intel 12e génération (16 fils), trimesh, OCP 8.0.1 (`cadquery-ocp`), Open3D 0.19.0,
sur CPU uniquement. Entrées : les `mesh.ply` ouverts (`closed` = non) de [M5-mesh](M5-mesh.md), en mm.

## Chaîne (`worker/snap2cad/steps/export.py`)

- **STL, OBJ, PLY** en mm. OBJ et GLB portent les couleurs de sommets. Le PLY est la copie de `mesh.ply`, avec ses
  attributs (`source`, `confidence`, `n_views`, `tri_angle_deg`).
- **GLB** en mètres : glTF 2.0 impose le mètre, un logiciel qui suit la norme l'ouvre donc à la bonne taille.
- **STEP facetté** (OCP), unité déclarée `SI_UNIT(.MILLI.,.METRE.)` : une face plane par triangle. Chaque sommet et
  chaque arête du mesh n'existent qu'une fois dans le modèle OCP, partagés par les triangles voisins : la coque est
  cousue par construction, sans `BRepBuilderAPI_Sewing`. Le plan de chaque face prend la normale du triangle,
  l'orientation du mesh (#124) est donc conservée ; un mesh fermé donne un solide de volume positif (test).
  Les courbes 2D des arêtes (pcurves) ne sont pas écrites : sur le prototype, le fichier passe de ≈ 2,4 Ko
  par triangle (12,3 Mo pour 5 120 triangles) à ≈ 1 Ko (21 Mo pour 20 480), et elles se recalculent sur un plan.
- **Simplification pour le STEP seul :** un STEP B-rep coûte ≈ 1 Ko par triangle, 950 000 triangles feraient
  ≈ 1 Go. Au-delà de `step_max_triangles` (20 000 par défaut), le mesh est simplifié par quadriques (Open3D) pour
  ce format, et l'écart des sommets du mesh complet à la surface du STEP est mesuré et écrit dans `report.json`.
- **`report.json`** : unités, échelle (`scale.json` : référence, mm par unité, contrôles), σ relatif de l'échelle,
  σ par sommet (`null` jusqu'à M7), couverture (`null` jusqu'à M6), taille et boîte englobante du mesh, fichiers
  et unités des exports, écart du STEP, avertissements de toutes les étapes (`checks` des résultats, contrôles de
  `scale.json` hors limite, `not_to_scale` sans échelle).

## Résultats

Relecture : trimesh pour STL, OBJ, PLY et GLB (GLB ramené en mm), `STEPControl_Reader` d'OCCT pour le STEP
(BRepCheck valide dans les 6 cas). « Boîte » : écart maximal de la boîte englobante relue à celle du mesh.

| Série | Triangles du mesh | Plafond STEP | Temps total (dont STEP) | STEP | Écart STEP → mesh (méd. / P90 / P99) | Boîte STEP | Relecture STEP |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pony (texturé) | 950 481 | 5 000 | 22,8 s (18,4 s) | 5,0 Mo | 0,061 / 0,174 / 0,331 mm | 0,42 mm | 2,7 s |
| Pony (texturé) | 950 481 | **20 000** | 27,0 s (22,5 s) | 20,7 Mo | 0,025 / 0,068 / 0,125 mm | 0,18 mm | 11,3 s |
| Pony (texturé) | 950 481 | 50 000 | 36,4 s (31,7 s) | 52,0 Mo | 0,013 / 0,035 / 0,063 mm | 0,08 mm | 29,9 s |
| Hammer `noir` | 279 547 | 5 000 | 4,5 s (3,7 s) | 5,0 Mo | 0,084 / 0,232 / 0,437 mm | 0,29 mm | 1,1 s |
| Hammer `noir` | 279 547 | **20 000** | 6,4 s (5,7 s) | 20,7 Mo | 0,030 / 0,086 / 0,171 mm | 0,01 mm | 5,5 s |
| Hammer `noir` | 279 547 | 50 000 | 10,6 s (9,8 s) | 51,9 Mo | 0,013 / 0,039 / 0,078 mm | 0,02 mm | 30,1 s |

Autres formats (identiques pour les trois plafonds) : boîte relue identique au mesh (écart 0,0 mm) pour STL, OBJ, PLY
et GLB.

| Série | STL | OBJ | PLY | GLB | Temps des 4 formats |
|---|---:|---:|---:|---:|---:|
| Pony | 45,3 Mo | 53,5 Mo | 23,1 Mo | 18,2 Mo | 3,1 à 3,6 s |
| Hammer `noir` | 13,3 Mo | 15,2 Mo | 6,8 Mo | 5,3 Mo | 0,6 s |

## Lecture

- **Plafond du STEP à 20 000 triangles :** l'écart au mesh complet reste sous 0,09 mm au P90 et 0,17 mm au P99,
  bien en dessous du critère de cote de M5 (P90 ≤ 0,5 mm, #57) et de l'écart du mesh au nuage (P90 0,37 et 1,73 mm,
  [M5-mesh](M5-mesh.md)). Le fichier fait 21 Mo et OCCT le relit en 5 à 11 s. À 50 000, la précision gagnée
  (0,04 mm au P90) ne justifie pas un fichier de 52 Mo relu en 30 s.
- Le temps du STEP est surtout celui de la simplification d'un mesh de 950 000 triangles (Pony) ; la construction
  OCP et l'écriture prennent quelques secondes pour 20 000 triangles.
- Les deux meshes sont ouverts (dessous non vu) : le STEP est une coque (`SHELL_BASED_SURFACE_MODEL`), pas un
  solide. Le solide n'apparaît qu'avec un mesh étanche, testé sur une sphère.
- Hammer remonte un avertissement `scale_reference_height_mm` : un contrôle de `scale.json` est hors limite sur ce
  projet. `report.json` le rapporte comme prévu ; ce n'est pas un défaut de l'export.

## Ouverture dans Fusion 360

Exports au plafond par défaut (20 000 triangles pour le STEP), importés par l'API de Fusion 360 (scripts, pas
l'interface), documents fermés sans enregistrement. Taille attendue : `mesh.size` de `report.json`.

| Fichier | Import | Temps | Corps obtenu | Taille X × Y × Z (mm) | Écart (mm) |
|---|---|---:|---|---|---|
| Pony `.step` | OK | 19,5 s | 1 corps surfacique (coque ouverte), 19 999 faces | 221,31 × 163,38 × 29,09 | −0,25 / −0,04 / −0,10 |
| Pony `.stl` | OK (mm choisi) | 2,8 s | maillage, 950 481 triangles | 221,56 × 163,42 × 29,18 | 0 / 0 / −0,01 (arrondi) |
| Pony `.obj` | OK (mm choisi) | 6,1 s | maillage, 950 481 triangles | 221,56 × 163,42 × 29,18 | 0 / 0 / −0,01 (arrondi) |
| Hammer `.step` | OK | 9,6 s | 1 corps surfacique (coque ouverte), 19 997 faces | 293,35 × 74,53 × 103,21 | +0,01 / 0 / +0,01 |
| Hammer `.stl` | OK (mm choisi) | 0,8 s | maillage, 279 547 triangles | 293,34 × 74,53 × 103,20 | 0 |
| Hammer `.obj` | OK (mm choisi) | 1,0 s | maillage, 279 547 triangles | 293,34 × 74,53 × 103,20 | 0 |
| Hammer `.glb` | **KO** | — | — | — | `Unsupport file format` |

- **STEP :** l'unité déclarée (mm) est respectée. Le STEP de Pony est 0,25 mm plus court en X (0,1 %), un peu plus
  que l'écart de boîte relu par OCCT (0,18 mm) : c'est l'effet de la simplification à 20 000 triangles, qui rogne
  les extrémités.
- **STL et OBJ :** ces formats n'ont pas d'unité. L'API demande d'en choisir une à chaque import ; en mm, l'échelle
  est exacte. Un import manuel laissé dans une autre unité donnerait une mauvaise échelle : le rapport et
  l'interface devront dire que ces fichiers sont en mm.
- **GLB :** Fusion n'importe pas le glTF (maillages : STL, OBJ, 3MF seulement). Le GLB sert à l'aperçu et aux
  outils 3D, pas à la CAO ; le STEP, le STL et l'OBJ couvrent Fusion.

## Non vérifié ici

- Ouverture dans **FreeCAD** : il n'est pas installé sur ce poste. La relecture par OCCT (le noyau de FreeCAD) en
  est un indice, pas la preuve : critère de #57.
- Unité proposée par défaut par la boîte de dialogue d'insertion de maillage de Fusion (import à la main).
- Exports d'un mesh fermé (`closed`) sur ces séries réelles : seule la sphère du test a été exportée en solide.
