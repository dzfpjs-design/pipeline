"""版本和构建提交。冻结包读构建时写入的提交号。"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from ._stamped_commit import COMMIT as STAMPED_COMMIT

VERSION = "0.1.0"


def commit_id() -> str:
    # 冻结包里的戳优先，这样 run_report 和 Info.plist 用同一次构建写入的提交号。
    if STAMPED_COMMIT.strip():
        return STAMPED_COMMIT.strip()
    env = os.environ.get("PIPEEXTRACT_COMMIT", "").strip()
    if env:
        return env
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[2],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        )
        sha = out.strip()
        if sha:
            return sha
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"
