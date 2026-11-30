"""Jalon M5, étape `mesh` : temps, taille du mesh et écart au nuage dense sur le synthétique.

Usage : uv run --project worker python -u -m tools.eval.mesh [série ...] [--no-save]
Projets `datasets/_eval/synth_*.s2c` (sortie `dense` déjà calculée, voir tools/eval/dense.py), avec et sans
fermeture. Résultats ajoutés dans docs/benchmarks/mesh.json. Précision par rapport au modèle : #56 et #57.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time

from snap2cad.project import Project
from snap2cad.steps import mesh
from tools.eval.dense import EVAL, ROOT, SERIES

OUT = ROOT / "docs/benchmarks/mesh.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("series", nargs="*")
    ap.add_argument("--no-save", action="store_true")
    a = ap.parse_args()
    rows, runs = [], [(s, c) for c in (False, True) for s in a.series or SERIES]
    for k, (s, closed) in enumerate(runs, 1):
        pr = Project(EVAL / f"synth_{s}.s2c")
        r = mesh.run(pr, {"closed": closed})
        row = {
            "series": s,
            "closed": closed,
            "n_points": pr.data["steps"]["dense"]["result"]["n_points"],
            "duration_s": r["duration_s"],
            **r["result"],
        }
        rows.append(row)
        print(f"[{k}/{len(runs)}] {s} closed={closed} : {json.dumps(row, ensure_ascii=False)}", flush=True)
    if a.no_save:
        return
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], check=False, capture_output=True, text=True, cwd=ROOT
    ).stdout.strip()
    entry = {
        "date": time.strftime("%Y-%m-%d"),
        "commit": commit,
        "method": "mesh.run sur dense/fused.ply : Poisson criblé Open3D, élagage par densité, "
        "petites composantes et arêtes non-manifold retirées, fermeture : trous ≤ max_hole_edges bouchés en éventail, "
        "attributs du point le plus proche ; écart = distance sommet → nuage",
        "params": mesh.PARAMS,
        "series": rows,
    }
    data = json.loads(OUT.read_text("utf-8")) if OUT.exists() else []
    OUT.write_text(json.dumps([*data, entry], indent=2, ensure_ascii=False) + "\n", "utf-8")


if __name__ == "__main__":
    main()
