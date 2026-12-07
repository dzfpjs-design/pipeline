"""版本、提交号和 macOS ad-hoc 签名顺序。

不使用 Developer ID，不公证，不关闭 Gatekeeper，不清除 quarantine。
ad-hoc 签名通过 codesign --verify 也不表示 Gatekeeper 会放行。
"""

from __future__ import annotations

import argparse
import os
import plistlib
import re
import subprocess
import sys
from pathlib import Path

from .buildinfo import VERSION

_COMMIT_RE = re.compile(r"^[0-9a-fA-F]{7,64}$")
_MACHO_MAGICS = {
    b"\xfe\xed\xfa\xce",
    b"\xfe\xed\xfa\xcf",
    b"\xce\xfa\xed\xfe",
    b"\xcf\xfa\xed\xfe",
    b"\xca\xfe\xba\xbe",
    b"\xbe\xba\xfe\xca",
}
_BUNDLE_SUFFIXES = {".framework", ".bundle", ".xpc", ".app"}
COMMIT_FILE_NAME = "PIPEEXTRACT_COMMIT.txt"


def valid_commit(value: str | None) -> str | None:
    if value is None:
        return None
    text = value.strip()
    if not text or text.lower() == "unknown":
        return None
    if _COMMIT_RE.fullmatch(text):
        return text.lower()
    return None


def resolve_build_commit(env: str | None, file_text: str | None, git_sha: str | None) -> str:
    """传入的提交号优先。没有 .git 时不能改写成 unknown。"""
    for candidate in (env, file_text, git_sha):
        found = valid_commit(candidate)
        if found:
            return found
    raise SystemExit(
        "需要真实提交号。请设置 PIPEEXTRACT_COMMIT=40位十六进制提交，"
        "或在源码根目录写 PIPEEXTRACT_COMMIT.txt（不要放进交接 zip，也不要造 .git）。"
        "git rev-parse 失败时不能写成 unknown。"
    )


def read_commit_file(root: Path) -> str | None:
    path = root / COMMIT_FILE_NAME
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8").strip()
    return text.splitlines()[0] if text else None


def git_head(root: Path) -> str | None:
    """只接受当前目录自己的 .git。父目录里的仓库不算，也不要为此新建 .git。"""
    try:
        top = subprocess.check_output(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=root,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        ).strip()
        if Path(top).resolve() != Path(root).resolve():
            return None
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.strip() or None


def resolve_here(root: Path | None = None) -> str:
    root = Path.cwd() if root is None else root
    return resolve_build_commit(
        os.environ.get("PIPEEXTRACT_COMMIT"),
        read_commit_file(root),
        git_head(root),
    )


def format_stamp(commit: str) -> str:
    sha = valid_commit(commit)
    if sha is None:
        raise ValueError(f"不是可用的提交号: {commit!r}")
    return f'COMMIT = "{sha}"\n'


def write_stamp(path: Path, commit: str) -> None:
    path.write_text(format_stamp(commit), encoding="utf-8")


def plist_updates(version: str, commit: str) -> dict[str, str]:
    short = version.strip() or VERSION
    sha = valid_commit(commit)
    if sha is None:
        raise ValueError(f"不是可用的提交号: {commit!r}")
    return {
        "CFBundleShortVersionString": short,
        "CFBundleVersion": short,
        "CFBundleGetInfoString": (
            f"pipeextract {short} commit {sha}; adhoc signature, no Team ID, not notarized"
        ),
        "PipeExtractVersion": short,
        "PipeExtractCommit": sha,
        "PipeExtractSigning": "adhoc-no-team-id-not-notarized",
    }


def stamp_info_plist(app: Path, version: str, commit: str) -> Path:
    plist = Path(app) / "Contents" / "Info.plist"
    if not plist.is_file():
        raise FileNotFoundError(f"没有 Info.plist: {plist}")
    data = plistlib.loads(plist.read_bytes())
    data.update(plist_updates(version, commit))
    plist.write_bytes(plistlib.dumps(data))
    return plist


def _is_macho(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            return handle.read(4) in _MACHO_MAGICS
    except OSError:
        return False


def sign_targets(app: Path) -> list[Path]:
    """从深到浅：先 Mach-O 和内层 bundle，最后才是 .app。"""
    root = Path(app)
    items: list[Path] = []
    for path in root.rglob("*"):
        if path.is_symlink():
            continue
        if path.is_file() and _is_macho(path):
            items.append(path)
        elif path.is_dir() and path.suffix in _BUNDLE_SUFFIXES and path != root:
            items.append(path)
    items.sort(key=lambda path: (-len(path.relative_to(root).parts), str(path)))
    items.append(root)
    return items


def adhoc_commands(app: Path) -> list[list[str]]:
    """签名不用 --deep。校验才用 --verify --deep --strict。身份是 ad-hoc 的 '-'。"""
    commands: list[list[str]] = []
    for target in sign_targets(app):
        command = ["/usr/bin/codesign", "--sign", "-", "--force", "--timestamp=none"]
        if target.is_file():
            command.append("--all-architectures")
        command.append(str(target))
        commands.append(command)
    commands.append(
        ["/usr/bin/codesign", "--verify", "--deep", "--strict", "--verbose=2", str(Path(app))]
    )
    return commands


def run_adhoc_sign(app: Path, runner=None) -> None:
    """在元数据写完之后签名。没有 codesign 就失败，不假装已经签过。"""
    commands = adhoc_commands(app)
    if runner is None:
        if not Path("/usr/bin/codesign").is_file():
            raise SystemExit("需要 macOS 的 /usr/bin/codesign。当前环境没有执行签名，也不能把未校验的包当最终产物。")
        runner = subprocess.run
    for command in commands:
        completed = runner(command, check=False, capture_output=True, text=True)
        if completed.returncode != 0:
            detail = (completed.stdout or "") + (completed.stderr or "")
            raise SystemExit(f"codesign 失败: {' '.join(command)}\n{detail}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m pipeextract.bundle_meta")
    parser.add_argument("command", choices=("resolve-commit", "write-stamp", "stamp", "adhoc-sign"))
    parser.add_argument("app", nargs="?")
    parser.add_argument("--commit", default="")
    parser.add_argument("--version", default=VERSION)
    parser.add_argument("--root", default="")
    args = parser.parse_args(argv)
    if args.command == "resolve-commit":
        root = Path(args.root) if args.root else Path.cwd()
        print(resolve_here(root))
        return 0
    if args.command == "write-stamp":
        sha = valid_commit(args.commit) or resolve_here(Path.cwd())
        write_stamp(Path("src/pipeextract/_stamped_commit.py"), sha)
        print(sha)
        return 0
    if not args.app:
        parser.error("stamp 和 adhoc-sign 需要 .app 路径")
    if args.command == "stamp":
        sha = valid_commit(args.commit) or resolve_here(Path.cwd())
        path = stamp_info_plist(Path(args.app), args.version, sha)
        print(f"已写入 {path} 版本 {args.version} 提交 {sha}。还没有重新签名。")
        return 0
    run_adhoc_sign(Path(args.app))
    print(f"已按从内到外的顺序做 ad-hoc 签名，并通过 codesign --verify --deep --strict。没有 Team ID，未公证。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
