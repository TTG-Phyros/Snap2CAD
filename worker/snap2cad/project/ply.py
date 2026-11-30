"""PLY binaire avec attributs par sommet (plan §5.2), et faces triangulaires pour les meshes."""

from __future__ import annotations

from itertools import takewhile
from pathlib import Path

import numpy as np

_TYPES = {np.dtype(np.float32): "float", np.dtype(np.uint8): "uchar"}
_FACE = np.dtype([("n", "u1"), ("v", "<i4", (3,))])


def write_ply(path: Path, xyz: np.ndarray, faces: np.ndarray | None = None, **attrs: np.ndarray) -> None:
    """Nuage de points, ou mesh si `faces` (M, 3) ; `attrs` : tableaux (N,) float32 ou uint8 (ex. red,
    green, blue, confidence)."""
    cols = {"x": xyz[:, 0], "y": xyz[:, 1], "z": xyz[:, 2], **attrs}
    cols = {k: np.asarray(v, np.float32 if k in "xyz" else None) for k, v in cols.items()}
    arr = np.empty(len(xyz), [(k, v.dtype.newbyteorder("<")) for k, v in cols.items()])
    for k, v in cols.items():
        arr[k] = v
    header = f"ply\nformat binary_little_endian 1.0\nelement vertex {len(xyz)}\n"
    header += "".join(f"property {_TYPES[v.dtype]} {k}\n" for k, v in cols.items())
    if faces is not None:
        header += f"element face {len(faces)}\nproperty list uchar int vertex_indices\n"
    with open(path, "wb") as f:
        f.write((header + "end_header\n").encode("ascii"))
        f.write(arr.tobytes())
        if faces is not None:
            tri = np.empty(len(faces), _FACE)
            tri["n"], tri["v"] = 3, faces
            f.write(tri.tobytes())


def _header(data: bytes, path: Path) -> tuple[list[str], int]:
    end = data.index(b"\n", data.index(b"end_header")) + 1  # COLMAP sous Windows : fins de ligne \r\n
    lines = data[:end].decode("ascii").splitlines()
    if "format binary_little_endian 1.0" not in lines:
        raise ValueError(f"PLY non pris en charge (binaire little-endian seulement) : {path}")
    if not next(s for s in lines if s.startswith("element")).startswith("element vertex"):
        raise ValueError(f"PLY non pris en charge (les sommets doivent venir en premier) : {path}")
    return lines, end


def read_ply(path: Path) -> np.ndarray:
    """Sommets d'un PLY binaire little-endian (le nôtre ou celui de COLMAP) : tableau structuré par attribut."""
    data = Path(path).read_bytes()
    lines, end = _header(data, path)
    i = next(k for k, s in enumerate(lines) if s.startswith("element vertex"))
    types = {v: k for k, v in _TYPES.items()}
    props = takewhile(lambda s: s.startswith("property"), lines[i + 1 :])
    dtype = [(s.split()[2], types[s.split()[1]].newbyteorder("<")) for s in props]
    return np.frombuffer(data, dtype, int(lines[i].split()[2]), end)


def read_faces(path: Path) -> np.ndarray:
    """Faces (M, 3) int32 d'un mesh écrit par `write_ply`."""
    data = Path(path).read_bytes()
    lines, end = _header(data, path)
    n = next((int(s.split()[2]) for s in lines if s.startswith("element face")), 0)
    tri = np.frombuffer(data, _FACE, n, end + read_ply(path).nbytes)
    if n and (tri["n"] != 3).any():
        raise ValueError(f"PLY : faces non triangulaires : {path}")
    return tri["v"]
