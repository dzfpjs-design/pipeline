"""发布构建：无 git 时的提交号、签名顺序、超大点云确认。不调用 codesign。"""

from __future__ import annotations

import plistlib
from pathlib import Path

import numpy as np
import pytest

from pipeextract.bundle_meta import (
    adhoc_commands,
    format_stamp,
    resolve_build_commit,
    resolve_here,
    run_adhoc_sign,
    stamp_info_plist,
)
from pipeextract.fullcloud import full_cloud_warning
from pipeextract.geom import radial_slice_kind
from pipeextract.models import Failure
from pipeextract.pipeline import _dedup_failures

ROOT = Path(__file__).resolve().parents[1]
SHA = "e7eb8833c5231a685a3a74f3d4b4f65edaa499c8"


def test_passed_commit_wins_and_unknown_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setenv("PIPEEXTRACT_COMMIT", SHA)
    assert resolve_here(tmp_path) == SHA
    monkeypatch.delenv("PIPEEXTRACT_COMMIT")
    assert resolve_build_commit(None, "abc1234", "bbbbbbb") == "abc1234"
    assert resolve_build_commit(None, None, "abc1234") == "abc1234"
    with pytest.raises(SystemExit):
        resolve_build_commit("unknown", None, None)
    with pytest.raises(SystemExit):
        resolve_here(tmp_path)


def test_commit_file_without_git(tmp_path, monkeypatch):
    monkeypatch.delenv("PIPEEXTRACT_COMMIT", raising=False)
    (tmp_path / "PIPEEXTRACT_COMMIT.txt").write_text(SHA + "\n", encoding="utf-8")
    assert not (tmp_path / ".git").exists()
    assert resolve_here(tmp_path) == SHA
    assert SHA in format_stamp(SHA)


def test_frozen_report_uses_the_stamped_commit(monkeypatch):
    import pipeextract.buildinfo as buildinfo

    monkeypatch.setattr(buildinfo, "STAMPED_COMMIT", SHA)
    monkeypatch.setenv("PIPEEXTRACT_COMMIT", "aaaaaaaa")
    assert buildinfo.commit_id() == SHA


def test_plist_matches_stamp_commit(tmp_path):
    app = tmp_path / "pipeextract.app"
    plist = app / "Contents" / "Info.plist"
    plist.parent.mkdir(parents=True)
    plist.write_bytes(plistlib.dumps({"CFBundleShortVersionString": "0.0.0"}))
    stamp_info_plist(app, "0.1.0", SHA)
    data = plistlib.loads(plist.read_bytes())
    assert data["CFBundleShortVersionString"] == "0.1.0"
    assert data["PipeExtractCommit"] == SHA
    assert format_stamp(SHA).strip() == f'COMMIT = "{data["PipeExtractCommit"]}"'


def _fake_app(tmp_path: Path) -> Path:
    app = tmp_path / "pipeextract.app"
    inner = app / "Contents" / "Frameworks" / "Foo.framework" / "Versions" / "A"
    inner.mkdir(parents=True)
    (inner / "Foo").write_bytes(b"\xcf\xfa\xed\xfe" + b"\x00" * 12)
    lib = app / "Contents" / "Frameworks" / "libbar.dylib"
    lib.write_bytes(b"\xcf\xfa\xed\xfe" + b"\x00" * 12)
    macos = app / "Contents" / "MacOS"
    macos.mkdir()
    (macos / "pipeextract").write_bytes(b"\xcf\xfa\xed\xfe" + b"\x00" * 12)
    (app / "Contents" / "Info.plist").write_bytes(b"plist")
    (app / "Contents" / "Resources").mkdir()
    (app / "Contents" / "Resources" / "note.txt").write_text("data", encoding="utf-8")
    return app


def test_adhoc_sign_order_is_inside_out_and_verify_is_strict(tmp_path):
    app = _fake_app(tmp_path)
    commands = adhoc_commands(app)
    signed = [Path(command[-1]) for command in commands[:-1]]
    foo = app / "Contents" / "Frameworks" / "Foo.framework" / "Versions" / "A" / "Foo"
    framework = app / "Contents" / "Frameworks" / "Foo.framework"
    assert signed.index(foo) < signed.index(framework) < signed.index(app)
    assert signed[-1] == app
    assert all("--deep" not in command for command in commands[:-1])
    assert all(command[1:4] == ["--sign", "-", "--force"] for command in commands[:-1])
    assert commands[-1][1:5] == ["--verify", "--deep", "--strict", "--verbose=2"]
    joined = "\n".join(" ".join(command) for command in commands)
    assert "Developer ID" not in joined
    assert "quarantine" not in joined
    assert "master-disable" not in joined
    note = app / "Contents" / "Resources" / "note.txt"
    assert str(note) not in joined

    class Result:
        returncode = 1
        stdout = "invalid Info.plist"
        stderr = ""

    def fail(command, check, capture_output, text):
        return Result()

    with pytest.raises(SystemExit):
        run_adhoc_sign(app, runner=fail)


def test_macos_script_stamps_before_sign_and_does_not_clobber_env():
    mac = (ROOT / "scripts" / "build_macos_arm64.sh").read_text(encoding="utf-8")
    code = "\n".join(line.split("#", 1)[0] for line in mac.splitlines())
    assert code.index("bundle_meta stamp") < code.index("bundle_meta adhoc-sign")
    assert "resolve-commit" in code
    assert "git rev-parse" not in code
    assert "xattr" not in code
    assert "master-disable" not in code
    assert "quarantine" not in code


def test_failure_list_reports_truncation_by_reason():
    items = []
    for i in range(100):
        items.append(
            Failure(
                "filled_section",
                "实心",
                0.1,
                0.5,
                0.01,
                0.9,
                1000 - i,
                np.array([i * 0.05, 0.0, 0.0]),
                np.array([0.0, 0.0, 1.0]),
            )
        )
    for i in range(3):
        items.append(
            Failure(
                "linear_edge",
                "直边",
                0.2,
                0.4,
                0.01,
                0.3,
                50 + i,
                np.array([0.0, float(i), 6.0]),
                np.array([1.0, 0.0, 0.0]),
            )
        )
    kept, summary = _dedup_failures(items, per_bucket=40, origin_z=48.0)
    assert summary["failure_total"] == 103
    assert summary["failure_listed"] == 43
    assert summary["failure_truncated"] == 60
    assert summary["failure_by_reason"]["filled_section"] == 100
    assert summary["failure_by_reason"]["linear_edge"] == 3
    assert summary["failure_z_bands_m"]["48"] == 100
    assert summary["failure_z_bands_m"]["54"] == 3
    assert sum(1 for item in kept if item.reason == "linear_edge") == 3


def test_filled_disk_is_not_a_thin_shell():
    radius = 1.88
    rng = np.random.default_rng(0)
    # 楼板：圆内均匀撒点。壳环只有一窄条。
    rr = radius * np.sqrt(rng.random(4000))
    theta = rng.random(4000) * 2 * np.pi
    # dist from axis is rr
    assert radial_slice_kind(rr, radius) == "filled_disk"
    shell = np.full(800, radius) + rng.normal(0, 0.01, 800)
    assert radial_slice_kind(shell, radius) == "shell_ring"


def test_small_sample_is_not_blocked_and_full_field_needs_explicit_continue():
    assert full_cloud_warning(1_140_066, cropped=False) is None
    assert full_cloud_warning(82_032_149, cropped=True) is None
    assert full_cloud_warning(82_032_149, cropped=False, allow=True) is None
    warning = full_cloud_warning(82_032_149, cropped=False)
    assert warning is not None
    assert "8200" in warning
    assert "取消" in warning
    ui = (ROOT / "src" / "pipeextract" / "ui.py").read_text(encoding="utf-8")
    assert "继续全场" in ui
    assert "setDefaultButton(cancel)" in ui
    cli = (ROOT / "src" / "pipeextract" / "cli.py").read_text(encoding="utf-8")
    assert cli.index("full_cloud_warning") < cli.index("run_job")
    assert "--allow-full-cloud" in cli
