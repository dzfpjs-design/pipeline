"""同一 seed 的重复提取，以及构建入口模块名。"""

from __future__ import annotations

import plistlib
import subprocess
import sys
from pathlib import Path

import numpy as np

from pipeextract.bundle_meta import plist_updates, stamp_info_plist
from pipeextract.config import Params
from pipeextract.extract import extract_cloud
from tests.synthetic import cylinder_points

ROOT = Path(__file__).resolve().parents[1]


def _signature(segments) -> list[tuple]:
    rows = []
    for seg in segments:
        radius = None if seg.class_name == "beam_or_column" else round(seg.shell_radius_m, 6)
        rows.append(
            (
                seg.class_name,
                seg.status,
                radius,
                round(seg.length_m, 5),
                seg.inlier_count,
                tuple(np.round(seg.direction, 4)),
            )
        )
    return rows


def test_same_seed_repeats_on_a_synthetic_cloud():
    pts = cylinder_points([0.2, 0.3, 0.0], [0.0, 0.0, 1.0], 0.11, 1.6, spacing=0.02, noise=0.001)
    files = np.zeros(len(pts), dtype=np.int32)
    params = Params()
    first, _ = extract_cloud(pts, files, params)
    second, _ = extract_cloud(pts, files, params)
    assert first and _signature(first) == _signature(second)


def test_build_scripts_use_pyinstaller_module_and_plist_stays_unsigned():
    for name in ("build_macos_arm64.sh", "build_linux_bundle.sh", "build_windows.ps1"):
        text = (ROOT / "scripts" / name).read_text(encoding="utf-8")
        code = "\n".join(line.split("#", 1)[0] for line in text.splitlines())
        assert "python -m pyinstaller" not in code
        assert "run_pyinstaller.py" in text
    script = ROOT / "scripts" / "run_pyinstaller.py"
    assert "import PyInstaller" in script.read_text(encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(script), "--version"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "PyInstaller" in proc.stdout
    updates = plist_updates("0.1.0", "abc1234")
    assert updates["CFBundleShortVersionString"] == "0.1.0"
    assert updates["PipeExtractCommit"] == "abc1234"
    assert "Team ID" not in updates["PipeExtractSigning"]
    assert "notarized" in updates["PipeExtractSigning"]
    app = ROOT / "build" / "plist-smoke" / "pipeextract.app"
    plist = app / "Contents" / "Info.plist"
    plist.parent.mkdir(parents=True, exist_ok=True)
    plist.write_bytes(plistlib.dumps({"CFBundleShortVersionString": "0.0.0", "CFBundleIdentifier": "local.pipeextract"}))
    stamp_info_plist(app, "0.1.0", "abc1234")
    data = plistlib.loads(plist.read_bytes())
    assert data["CFBundleShortVersionString"] == "0.1.0"
    assert data["PipeExtractCommit"] == "abc1234"
    assert "TeamIdentifier" not in data
    mac = (ROOT / "scripts" / "build_macos_arm64.sh").read_text(encoding="utf-8")
    assert mac.index("bundle_meta stamp") < mac.index("bundle_meta adhoc-sign")
    assert "git rev-parse" not in "\n".join(line.split("#", 1)[0] for line in mac.splitlines())
