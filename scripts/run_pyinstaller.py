"""官方构建入口。模块名是 PyInstaller，不是 pyinstaller。"""

from __future__ import annotations

import sys

import PyInstaller
from PyInstaller.__main__ import run


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    print(f"PyInstaller {PyInstaller.__version__} module={PyInstaller.__name__}", flush=True)
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
