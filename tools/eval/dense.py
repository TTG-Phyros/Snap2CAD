"""Jalon M5, étape `dense` : VRAM et temps de PatchMatch en profils `full` et `degraded` sur le synthétique.

Usage : uv run --project worker python -u -m tools.eval.dense [série ...] [--profiles full degraded]
        [--margin 10] [--set num_samples=10 num_iterations=3 ...] [--no-save]
`--margin 10` : recadrage = image entière (pire cas : objet plein cadre, plafond `max_image_size` atteint).
`--set` : réglages du profil (max_image_size, num_src_images, num_samples) ou de PatchMatch (num_iterations, …).
Projets `datasets/_eval/synth_*.s2c` (sorties `ba`, `segment` et `scale` déjà calculées). Le profil est forcé :
sur une carte de 6 Go, `full` mesure ce que demanderait une carte de 8 Go (échec si cela ne tient pas).
VRAM : pic d'occupation de la carte (nvidia-smi) pendant COLMAP, moins l'occupation au lancement.
Résultats ajoutés dans docs/benchmarks/dense.json. Précision et complétude : #56 et #57.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from snap2cad import device
from snap2cad.project import Project
from snap2cad.steps import dense

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "datasets/_eval"
OUT = ROOT / "docs/benchmarks/dense.json"
# Objet texturé et objet noir mat (≈ 30 min par série et par profil sur une RTX 3060 Laptop).
SERIES = ["Pony_C_Clamp_1440__base", "Cole_Hardware_Hammer_Black__noir"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("series", nargs="*")
    ap.add_argument("--profiles", nargs="+", default=["degraded", "full"])
    ap.add_argument("--margin", type=float, help="marge du recadrage (× côté du masque ; 10 : image entière)")
    ap.add_argument("--set", nargs="*", default=[], metavar="CLÉ=VALEUR")
    ap.add_argument("--no-save", action="store_true")
    a = ap.parse_args()
    sets = {k: float(v) if "." in v else int(v) for k, v in (x.split("=", 1) for x in a.set)}
    pm = {k: v for k, v in sets.items() if k in dense.PARAMS["patch_match"]}
    overrides = {
        **({"margin": a.margin} if a.margin is not None else {}),
        **({"patch_match": {**dense.PARAMS["patch_match"], **pm}} if pm else {}),
        **({"settings": st} if (st := {k: v for k, v in sets.items() if k not in pm}) else {}),
    }
    os.environ.setdefault("SNAP2CAD_MODELS", str(ROOT / "models"))
    series = a.series or SERIES
    mem = device.nvidia_memory_mb()
    rows, k, n = [], 0, len(series) * len(a.profiles)
    for prof in a.profiles:
        for s in series:
            k += 1
            row = {"series": s, "profile": prof}
            try:
                r = dense.run(Project(EVAL / f"synth_{s}.s2c"), {"profile": prof, **overrides})
                row |= {"peak_vram_mb": r["peak_vram_mb"], "duration_s": r["duration_s"], **r["result"]}
            except RuntimeError as e:
                row["error"] = str(e).splitlines()[0]
            rows.append(row)
            print(
                f"[{k}/{n}] {prof} {s} : "
                + json.dumps(
                    {
                        x: row.get(x)
                        for x in ("peak_vram_mb", "duration_s", "n_points", "crop_fraction", "error")
                    }
                ),
                flush=True,
            )
    summary = {}
    for prof in a.profiles:
        ok = [r for r in rows if r["profile"] == prof and "error" not in r]
        summary[prof] = {
            "settings": {**dense.PROFILES[prof], **overrides.get("settings", {})},
            "n_ok": len(ok),
            "n": sum(r["profile"] == prof for r in rows),
            **{
                f"{x}_max": max((r[x] for r in ok if r[x] is not None), default=None)
                for x in ("peak_vram_mb", "duration_s")
            },
            "duration_s_median": float(np.median([r["duration_s"] for r in ok])) if ok else None,
            "n_points_median": float(np.median([r["n_points"] for r in ok])) if ok else None,
        }
    print("résumé :", json.dumps(summary, ensure_ascii=False))
    if a.no_save:
        return
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], check=False, capture_output=True, text=True, cwd=ROOT
    ).stdout.strip()
    entry = {
        "date": time.strftime("%Y-%m-%d"),
        "commit": commit,
        "gpu": {"total_mb": mem[0], "used_at_start_mb": mem[1]} if mem else None,
        "method": "dense.run : images non distordues (pycolmap), recadrage par vue sur le masque objet, COLMAP "
        f"{dense.colmap_version(dense.colmap_bin())} PatchMatch CUDA (photométrique puis géométrique), fusion limitée "
        "aux masques ; VRAM = pic nvidia-smi − occupation au lancement",
        "params": dense.PARAMS,
        "overrides": overrides,
        "summary": summary,
        "series": rows,
    }
    data = json.loads(OUT.read_text("utf-8")) if OUT.exists() else []
    OUT.write_text(json.dumps([*data, entry], indent=2, ensure_ascii=False) + "\n", "utf-8")


if __name__ == "__main__":
    main()
