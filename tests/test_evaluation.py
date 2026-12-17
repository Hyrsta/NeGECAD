import os

import pytest
import trimesh

from negecad.evaluation import feature_type, surface_iou
from negecad.evaluation.metrics import (
    best_per_mesh,
    chamfer_distance,
    select_best_candidates,
    summarize,
    volumetric_iou,
)

score_program = pytest.importorskip("negecad.evaluation.scoring").score_program

# Spawned child processes import CadQuery again, which can take several seconds.
TIMEOUT = 60


def unit_box():
    return trimesh.creation.box(extents=(1.0, 1.0, 1.0)).apply_translation((0.5, 0.5, 0.5))


@pytest.fixture
def split(tmp_path):
    gt_dir, py_dir, mesh_dir = (tmp_path / name for name in ("gt", "py", "meshes"))
    for directory in (gt_dir, py_dir, mesh_dir):
        directory.mkdir()
    unit_box().export(gt_dir / "box.stl")
    (py_dir / "box+0.py").write_text("import cadquery as cq\nr = cq.Workplane('XY').box(4, 4, 4)\n")
    (py_dir / "box+1.py").write_text("r = 1 / 0\n")
    return gt_dir, py_dir, mesh_dir


def test_volumetric_iou_and_chamfer_of_identical_solids():
    assert volumetric_iou(unit_box(), unit_box()) == pytest.approx(1.0, abs=1e-6)
    assert chamfer_distance(unit_box(), unit_box(), 4096, seed=0) < 1e-3


def test_chamfer_is_reproducible_with_a_seed():
    shifted = unit_box().apply_translation((0.1, 0.0, 0.0))
    assert chamfer_distance(unit_box(), shifted, 1024, seed=3) == chamfer_distance(
        unit_box(), shifted, 1024, seed=3
    )


def test_score_program(split):
    gt_dir, py_dir, mesh_dir = split
    kwargs = dict(
        pred_py_dir=str(py_dir),
        pred_mesh_dir=str(mesh_dir),
        gt_mesh_dir=str(gt_dir),
        n_points=2048,
        timeout=TIMEOUT,
        seed=42,
    )
    good = score_program("box+0.py", **kwargs)
    bad = score_program("box+1.py", **kwargs)
    assert good["file_name"] == "box" and good["id"] == "0"
    assert good["iou"] == pytest.approx(1.0, abs=1e-3)
    assert bad["cd"] is None and bad["iou"] is None
    assert os.path.exists(mesh_dir / "box+0.stl")
    assert not os.path.exists(mesh_dir / "box+1.stl")


def test_metrics_take_the_best_candidate_of_each_mesh():
    results = [
        {"file_name": "a", "id": "0", "iou": 0.5, "cd": 0.002},
        {"file_name": "a", "id": "1", "iou": 0.7, "cd": 0.004},
        {"file_name": "b", "id": "0", "iou": None, "cd": None},
    ]
    per_mesh = best_per_mesh(results)
    assert per_mesh == {"a": (0.7, 0.002), "b": (None, None)}
    summary = summarize(per_mesh)
    assert summary["mean_iou"] == pytest.approx(0.7)
    assert summary["median_cd"] == pytest.approx(2.0)
    assert summary["ir"] == pytest.approx(50.0)

    selected, invalid = select_best_candidates(results, select_by="iou")
    assert selected["a"]["best_name"] == "a+1.py"
    assert invalid == ["b"]
    assert select_best_candidates(results, select_by="cd")[0]["a"]["id"] == "0"


def test_surface_iou(tmp_path):
    gt = tmp_path / "gt.stl"
    pred = tmp_path / "pred.stl"
    unit_box().export(gt)
    trimesh.creation.box(extents=(3.0, 3.0, 3.0)).export(pred)
    assert float(surface_iou.surface_iou(gt, pred, n_points=20000, seed=0)["siou"]) > 0.95
    assert surface_iou.surface_iou(gt, tmp_path / "missing.stl")["siou"] == "0.0"

    stats = surface_iou.summarize([0.0, 0.8, 0.9, 1.0])
    assert stats["valid_only"] == pytest.approx(90.0)
    assert stats["failures_as_zero"] == pytest.approx(85.0)
    assert stats["ir"] == pytest.approx(25.0)


def test_feature_type(tmp_path):
    trimesh.creation.box().export(tmp_path / "box.stl")
    trimesh.creation.cylinder(radius=0.5, height=1.0, sections=64).export(tmp_path / "cyl.stl")
    box = feature_type.classify_mesh(str(tmp_path / "box.stl"))
    cylinder = feature_type.classify_mesh(str(tmp_path / "cyl.stl"))
    assert box[feature_type.PAPER_COLUMN] == 0
    assert cylinder[feature_type.PAPER_COLUMN] == 1
