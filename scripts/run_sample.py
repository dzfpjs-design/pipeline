"""在仓库外跑真实样块。点云和带坐标的结果都不写入 git。

样块 zip 不会随代码提交。把 zip 放在本机后：

    python scripts/run_sample.py /path/to/pipe_development_sample_fdab.zip /path/to/output_dir
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pipeextract.pipeline import run_job  # noqa: E402


def main() -> int:
    if len(sys.argv) != 3:
        print("用法: python scripts/run_sample.py 样块.zip 独立输出目录")
        return 2
    zip_path = Path(sys.argv[1]).expanduser().resolve()
    output = Path(sys.argv[2]).expanduser().resolve()
    unpack = Path("/tmp/pipeextract-sample-unpack")
    if unpack.exists():
        import shutil

        shutil.rmtree(unpack)
    unpack.mkdir(parents=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(unpack)
    las = sorted(unpack.rglob("*.las")) + sorted(unpack.rglob("*.laz"))
    if not las:
        print("zip 里没有 LAS/LAZ")
        return 1
    print("样块文件:")
    for path in las:
        print(" ", path)

    def progress(frac: float, text: str) -> None:
        print(f"[{frac * 100:5.1f}%] {text}", flush=True)

    result = run_job(las, output, progress=progress)
    print("---")
    print(f"用时 {result.report['seconds']} 秒，峰值内存 {result.report['peak_rss_mb']} MB")
    print(f"使用点数 {result.report['points_used']} / 文件头 {result.report['header_point_count']}")
    print(f"对象 {result.report['segment_count']}，拒绝记录 {result.report['failure_count']}")
    print(f"分类计数 {result.report['counts']}")
    print(f"源文件未改 {result.report['sources_unchanged']}")
    for seg in result.segments:
        radius = "非圆" if seg.class_name == "beam_or_column" else f"{seg.shell_radius_m:.3f}m"
        print(
            f"  {seg.segment_id} {seg.class_name} {seg.status} r={radius} "
            f"L={seg.length_m:.2f} rms={seg.rms_m:.4f} cov={seg.angular_coverage:.2f} n={seg.inlier_count}"
        )
    print(f"输出目录 {result.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
