#!/bin/sh
# 在 Apple Silicon Mac 上用已经装好的 Python 3.11 构建。
# 不要使用系统自带的 /usr/bin/python3（这台机器上是 3.9）。
# 脚本只创建仓库里的 .venv 和 dist/，不安装全局 Python，也不改输入点云。
# 交接 zip 不含 .git。构建前设置 PIPEEXTRACT_COMMIT 为交接说明里的真实提交。
# 先写 Info.plist，再从内到外 ad-hoc 签名，并用 codesign --verify --deep --strict。
# 没有 Team ID，未公证。不清除 quarantine，不关闭 Gatekeeper。
# ad-hoc 通过 verify 也不表示 Gatekeeper 会放行。Linux 上没有 codesign，不能在这里宣称已验证。
set -eu
cd "$(dirname "$0")/.."
if [ -n "${PYTHON:-}" ]; then
  PY=$PYTHON
elif command -v python3.11 >/dev/null 2>&1; then
  PY=$(command -v python3.11)
else
  echo "需要本机已有的 Python 3.11，例如 python3.11。" >&2
  echo "不要用系统 Python 3.9，也不要为这次构建新装运行时。" >&2
  exit 1
fi
"$PY" - <<'PY'
import sys
if sys.version_info < (3, 11) or sys.version_info >= (3, 14):
    raise SystemExit(f"需要 Python 3.11–3.13，当前是 {sys.version}")
print(sys.version)
PY
"$PY" -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-dev.txt
export PYTHONPATH=src
COMMIT=$(python -m pipeextract.bundle_meta resolve-commit)
STAMP_BACKUP=$(mktemp)
cp src/pipeextract/_stamped_commit.py "$STAMP_BACKUP"
restore_stamp() {
  cp "$STAMP_BACKUP" src/pipeextract/_stamped_commit.py
  rm -f "$STAMP_BACKUP"
}
trap restore_stamp EXIT
python -m pipeextract.bundle_meta write-stamp --commit "$COMMIT"
# 模块名是 PyInstaller。python -m pyinstaller 在大小写敏感的导入里会失败。
python scripts/run_pyinstaller.py --version
python scripts/run_pyinstaller.py --noconfirm --clean --name pipeextract --windowed \
  --target-arch arm64 --paths src app_entry.py
python -m pipeextract.bundle_meta stamp dist/pipeextract.app --commit "$COMMIT"
python -m pipeextract.bundle_meta adhoc-sign dist/pipeextract.app
echo "产物在 dist/pipeextract.app 。版本 0.1.0 ，提交 ${COMMIT}。"
echo "Info.plist 与冻结包里的 run_report commit 都来自这个提交号。"
echo "这是 ad-hoc 签名，没有 Team ID，未公证。不表示 Gatekeeper 可通过。"
