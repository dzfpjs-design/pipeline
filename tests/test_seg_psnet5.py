"""PSNet5 加载器、类别映射、缺数据时拒绝训练。不依赖真实数据集，也不启动训练。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pipeextract.cli import main as cli_main
from pipeextract.seg.classes import (
    PSNET5_CLASSES,
    class_id,
    map_psnet5_name,
    pipeextract_class_for,
    should_fit_cylinder,
)
from pipeextract.seg.dataset import class_weights, discover_psnet5_root, iter_spheres, load_psnet5
from pipeextract.seg.train import dry_run, TrainConfig, main as train_main


def _write_txt(path: Path, xyz: np.ndarray, rgb: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if rgb:
        colors = np.full((len(xyz), 3), 120.0)
        np.savetxt(path, np.hstack([xyz, colors]), fmt="%.4f")
    else:
        np.savetxt(path, xyz, fmt="%.4f")


def _tiny_psnet5(root: Path) -> Path:
    """两区、每区一间，覆盖五类。"""
    rng = np.random.default_rng(0)
    for area, z0 in (("Area_1", 0.0), ("Area_3", 10.0)):
        ann = root / area / "Room_1" / "Annotations"
        _write_txt(ann / "pipe_1.txt", rng.normal(0, 0.05, size=(80, 3)) + np.array([0, 0, z0]))
        _write_txt(ann / "pump_1.txt", rng.normal(0, 0.08, size=(40, 3)) + np.array([1, 0, z0]))
        _write_txt(ann / "tank_1.txt", rng.normal(0, 0.20, size=(60, 3)) + np.array([2, 0, z0]))
        _write_txt(ann / "ibeam_1.txt", rng.normal(0, 0.04, size=(50, 3)) + np.array([0, 1, z0]))
        _write_txt(ann / "rbeam_2.txt", rng.normal(0, 0.04, size=(45, 3)) + np.array([0, 2, z0]), rgb=True)
        _write_txt(ann / "clutter_1.txt", rng.normal(0, 0.1, size=(10, 3)))  # 应跳过
    return root


def test_class_name_aliases():
    assert map_psnet5_name("I-beam_03") == "ibeam"
    assert map_psnet5_name("rbeam_2") == "rbeam"
    assert map_psnet5_name("PIPE") == "pipe"
    assert map_psnet5_name("clutter_1") is None
    assert class_id("tank") == PSNET5_CLASSES.index("tank")
    assert pipeextract_class_for("pipe") == "pipe"
    assert pipeextract_class_for("ibeam") == "beam_or_column"
    assert pipeextract_class_for("rbeam") == "beam_or_column"
    assert pipeextract_class_for("tank") == "tank_candidate"
    assert should_fit_cylinder("pipe") is True
    assert should_fit_cylinder("tank") is False
    assert should_fit_cylinder("pump") is False


def test_load_tiny_psnet5(tmp_path: Path):
    root = _tiny_psnet5(tmp_path / "PSNet5")
    assert discover_psnet5_root(root) == root.resolve()
    assert discover_psnet5_root(tmp_path) == root.resolve()
    data = load_psnet5(tmp_path)
    assert data.n_points == (80 + 40 + 60 + 50 + 45) * 2
    assert set(data.areas()) == {"Area_1", "Area_3"}
    hist = data.class_histogram()
    assert hist["pipe"] == 160
    assert hist["rbeam"] == 90
    train, val = data.split_by_area("Area_3")
    assert len(train) == 1 and len(val) == 1
    assert train[0].area == "Area_1"
    assert any("clutter_1.txt" in p for p in data.skipped_files)
    weights = class_weights(hist)
    assert weights.shape == (5,)
    assert abs(float(weights.mean()) - 1.0) < 1e-6


def test_iter_spheres_shapes(tmp_path: Path):
    root = _tiny_psnet5(tmp_path / "PSNet5")
    room = load_psnet5(root).rooms[0]
    rng = np.random.default_rng(1)
    samples = list(
        iter_spheres(
            room.xyz,
            room.labels,
            room.rgb,
            radius=3.0,
            n_points=32,
            voxel_m=0.2,
            rng=rng,
            max_spheres=5,
        )
    )
    assert samples
    assert samples[0]["xyz"].shape == (32, 3)
    assert samples[0]["labels"].shape == (32,)


def test_train_refuses_missing_data(tmp_path: Path):
    missing = tmp_path / "no-such-psnet5"
    rc = train_main(["--data", str(missing), "--output", str(tmp_path / "out")])
    assert rc == 2
    assert not (tmp_path / "out" / "last.pt").exists()


def test_dry_run_on_tiny_set(tmp_path: Path, capsys):
    root = _tiny_psnet5(tmp_path / "PSNet5")
    rc = dry_run(TrainConfig(data=str(root), output=str(tmp_path / "out")))
    assert rc == 0
    # dry-run 不得写权重
    assert not (tmp_path / "out" / "last.pt").exists()


def test_cli_seg_train_dry_run(tmp_path: Path):
    root = _tiny_psnet5(tmp_path / "PSNet5")
    rc = cli_main(["seg-train", "--data", str(root), "--output", str(tmp_path / "out"), "--dry-run"])
    assert rc == 0
    rc = cli_main(["seg-train", "--data", str(tmp_path / "empty"), "--output", str(tmp_path / "out")])
    assert rc == 2
