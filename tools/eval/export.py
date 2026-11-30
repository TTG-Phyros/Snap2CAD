"""Jalon M5, étape `export` : temps, tailles et relecture des exports sur le synthétique.

Usage : uv run --project worker python -u -m tools.eval.export [série ...] [--max 5000 20000 ...] [--no-save]
Projets `datasets/_eval/synth_*.s2c` (sortie `mesh` déjà calculée, voir tools/eval/mesh.py ; mesh ouvert, PARAMS
par défaut). Pour chaque plafond de triangles du STEP : export, puis relecture de chaque fichier (trimesh, lecteur
STEP d'OCCT) et comparaison de la boîte englobante à celle du mesh. Ouverture dans FreeCAD et
Fusion 360 : #57. Résultats ajoutés dans docs/benchmarks/export.json.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time

import numpy as np
import trimesh
from OCP.Bnd import Bnd_Box
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_Reader

from snap2cad.project import Project
from snap2cad.steps import export, mesh
from tools.eval.dense import EVAL, ROOT, SERIES

OUT = ROOT / "docs/benchmarks/export.json"


def step_check(path) -> dict:
    t = time.perf_counter()
    rd = STEPControl_Reader()
    if rd.ReadFile(str(path)) != IFSelect_RetDone:
        return {"read": False}
    rd.TransferRoots()
    shape = rd.OneShape()
    read_s = time.perf_counter() - t
    b = Bnd_Box()
    BRepBndLib.Add_s(shape, b, False)
    box = np.array([c.Coord() for c in (b.CornerMin(), b.CornerMax())])
    return {
        "read": True,
        "read_s": round(read_s, 2),
        "valid": BRepCheck_Analyzer(shape).IsValid(),
        "box": box,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("series", nargs="*")
    ap.add_argument("--max", type=int, nargs="+", default=[5000, 20000, 50000])
    ap.add_argument("--no-save", action="store_true")
    a = ap.parse_args()
    rows, runs = [], [(s, m) for s in a.series or SERIES for m in a.max]
    for k, (s, m) in enumerate(runs, 1):
        pr = Project(EVAL / f"synth_{s}.s2c")
        mesh.run(pr)  # mesh ouvert par défaut (le cache rend la main si déjà fait)
        r = export.run(pr, {"step_max_triangles": m})
        report = json.loads((pr.root / "report.json").read_text("utf-8"))
        ref = np.array([report["mesh"]["bbox_min"], report["mesh"]["bbox_max"]])
        box_err = {}
        for fmt in ("stl", "obj", "ply", "glb"):
            tm = trimesh.load(pr.root / report["exports"][fmt]["file"], force="mesh", process=False)
            f = 1e3 if report["export_units"][fmt] == "m" else 1.0
            box_err[fmt] = round(float(np.abs(tm.bounds * f - ref).max()), 4)
        st = step_check(pr.root / report["exports"]["step"]["file"])
        box_err["step"] = round(float(np.abs(st.pop("box") - ref).max()), 4)
        row = {
            "series": s,
            "step_max_triangles": m,
            "n_triangles": report["mesh"]["n_triangles"],
            "size_mm": report["mesh"]["size"],
            "duration_s": r["duration_s"],
            "times_s": r["result"]["times_s"],
            "mbytes": {fmt: round(e["bytes"] / 2**20, 2) for fmt, e in report["exports"].items()},
            "step": report["step"],
            "step_read": st,
            "bbox_err_mm": box_err,  # écart max de la boîte englobante relue à celle du mesh
            "warnings": [w["code"] for w in report["warnings"]],
        }
        rows.append(row)
        print(f"[{k}/{len(runs)}] {s} max={m} : {json.dumps(row, ensure_ascii=False)}", flush=True)
    if a.no_save:
        return
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], check=False, capture_output=True, text=True, cwd=ROOT
    ).stdout.strip()
    entry = {
        "date": time.strftime("%Y-%m-%d"),
        "commit": commit,
        "method": "export.run sur mesh.ply (mesh ouvert, PARAMS par défaut) pour plusieurs plafonds de triangles "
        "du STEP ; relecture trimesh (STL, OBJ, PLY, GLB) et STEPControl_Reader d'OCCT (STEP) ; "
        "dist_to_mesh = distance des sommets du mesh complet à la surface du STEP simplifié",
        "params": export.PARAMS,
        "series": rows,
    }
    data = json.loads(OUT.read_text("utf-8")) if OUT.exists() else []
    OUT.write_text(json.dumps([*data, entry], indent=2, ensure_ascii=False) + "\n", "utf-8")


if __name__ == "__main__":
    main()
