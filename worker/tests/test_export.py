import json

import numpy as np
import pytest
import trimesh
from OCP.Bnd import Bnd_Box
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_Reader
from OCP.TopAbs import TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer

from snap2cad.project import Project
from snap2cad.project.ply import write_ply
from snap2cad.steps import export

R = 20.0  # mm


def make_project(tmp_path, tm, units="mm", mesh_checks=()):
    v = np.asarray(tm.vertices)
    n = len(v)
    write_ply(
        tmp_path / "mesh.ply",
        v,
        np.asarray(tm.faces),
        red=np.full(n, 200, np.uint8),
        green=np.full(n, 10, np.uint8),
        blue=np.zeros(n, np.uint8),
        source=np.zeros(n, np.uint8),
        confidence=np.ones(n, np.float32),
    )
    pr = Project(tmp_path)
    pr.data["steps"]["mesh"] = {"status": "done", "result": {"units": units, "checks": list(mesh_checks)}}
    pr.save()
    return Project(tmp_path)


def read_step(path):
    rd = STEPControl_Reader()
    assert rd.ReadFile(str(path)) == IFSelect_RetDone
    rd.TransferRoots()
    return rd.OneShape()


def count(shape, kind):
    e, n = TopExp_Explorer(shape, kind), 0
    while e.More():
        n, _ = n + 1, e.Next()
    return n


def bbox(shape):
    b = Bnd_Box()
    BRepBndLib.Add_s(shape, b, False)
    return np.array([c.Coord() for c in (b.CornerMin(), b.CornerMax())]).ravel()


def test_export_closed_sphere(tmp_path):
    tm = trimesh.creation.icosphere(3, radius=R)
    r = export.run(make_project(tmp_path, tm))
    files = {fmt: tmp_path / f"exports/{tmp_path.name}.{fmt}" for fmt in export.FORMATS}
    assert all(f.is_file() for f in files.values())

    for fmt in ("stl", "obj", "ply"):  # en mm
        back = trimesh.load(files[fmt], force="mesh", process=False)
        assert len(back.faces) == len(tm.faces), fmt
        np.testing.assert_allclose(back.bounds, tm.bounds, atol=1e-3)
    obj = trimesh.load(files["obj"], force="mesh", process=False)
    assert (obj.visual.vertex_colors[:, :3] == [200, 10, 0]).all()
    glb = trimesh.load(files["glb"], force="mesh", process=False)  # en mètres
    np.testing.assert_allclose(glb.bounds, tm.bounds / 1000, atol=1e-6)

    text = files["step"].read_text("ascii", errors="replace")
    assert "SI_UNIT(.MILLI.,.METRE.)" in text and "PCURVE" not in text
    shape = read_step(files["step"])
    assert BRepCheck_Analyzer(shape).IsValid()
    assert count(shape, TopAbs_SOLID) == 1 and count(shape, TopAbs_FACE) == len(tm.faces)
    np.testing.assert_allclose(bbox(shape), np.r_[tm.bounds[0], tm.bounds[1]], atol=1e-3)
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    np.testing.assert_allclose(props.Mass(), tm.volume, rtol=1e-6)  # volume > 0 : faces vers l'extérieur

    report = json.loads((tmp_path / "report.json").read_text("utf-8"))
    assert report["units"] == "mm" and report["export_units"]["glb"] == "m"
    assert report["step"] == {"n_triangles": len(tm.faces), "solid": True, "dist_to_mesh": dict.fromkeys(
        ("p50", "p90", "p99"), 0.0)}  # fmt: skip
    assert report["mesh"]["watertight"] and report["warnings"] == []
    assert report["sigma"]["per_vertex_mm"] is None and report["coverage"] is None
    assert export.run(Project(tmp_path)) == r  # cache : pas de nouveau calcul


def test_export_open_simplified(tmp_path):
    """Mesh ouvert (calotte ôtée), sans échelle, simplifié pour le STEP : coque cousue, avertissements."""
    tm = trimesh.creation.icosphere(4, radius=R)
    tm.update_faces(tm.triangles_center[:, 2] < 0.8 * R)
    tm.remove_unreferenced_vertices()
    check = {"level": "warning", "code": "mesh_open", "message": "trous"}
    r = export.run(
        make_project(tmp_path, tm, units="sparse", mesh_checks=[check]), {"step_max_triangles": 1000}
    )
    s = r["result"]["step"]
    assert 900 <= s["n_triangles"] <= 1000 and not s["solid"]
    assert 0 < s["dist_to_mesh"]["p90"] < 0.01 * R

    shape = read_step(tmp_path / f"exports/{tmp_path.name}.step")
    assert BRepCheck_Analyzer(shape).IsValid()
    assert count(shape, TopAbs_SOLID) == 0 and count(shape, TopAbs_SHELL) == 1  # une seule coque : cousue
    report = json.loads((tmp_path / "report.json").read_text("utf-8"))
    assert [w["code"] for w in report["warnings"]] == ["mesh_open", "not_to_scale"]
    assert report["warnings"][0]["step"] == "mesh"
    assert report["export_units"]["glb"] == "sparse"
    glb = trimesh.load(tmp_path / f"exports/{tmp_path.name}.glb", force="mesh", process=False)
    np.testing.assert_allclose(glb.bounds, tm.bounds, atol=1e-4)  # pas de passage aux mètres sans échelle


def test_export_scale_report(tmp_path):
    pr = make_project(tmp_path, trimesh.creation.icosphere(1, radius=R))
    scale = {
        "reference": {"type": "card"},
        "mm_per_unit": 12.5,
        "sigma_rel": 0.001,
        "checks_ok": False,
        "checks": {"reference_tilt_deg": {"value": 3.2, "limit": 1.0, "ok": False}},
    }
    (tmp_path / "scale.json").write_text(json.dumps(scale), "utf-8")
    export.run(pr)
    report = json.loads((tmp_path / "report.json").read_text("utf-8"))
    assert report["scale"] == {"reference": {"type": "card"}, "mm_per_unit": 12.5, "checks_ok": False}
    assert report["sigma"]["scale_rel"] == 0.001
    assert [w["code"] for w in report["warnings"]] == ["scale_reference_tilt_deg"]


def test_clean_drops_degenerate():
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [2, 0, 0], [5, 5, 5]], float)
    v2, f2 = export.clean(v, np.array([[0, 1, 2], [0, 1, 3]]))  # 2e triangle plat (aire nulle)
    assert len(f2) == 1 and len(v2) == 3


def test_empty_mesh_raises(tmp_path):
    make_project(tmp_path, trimesh.Trimesh(np.eye(3), np.zeros((0, 3), int)))
    with pytest.raises(RuntimeError, match="sans triangles"):
        export.run(Project(tmp_path))
