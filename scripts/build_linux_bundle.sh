#!/bin/sh
# 仅在真实点云跑通之后手动执行。不要在每次提交时自动打包。
# 这里生成的是当前 Linux 的目录包。macOS 和 Windows 安装包不能在这台机器上构建或验证。
set -eu
cd "$(dirname "$0")/.."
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
python scripts/run_pyinstaller.py --version
python scripts/run_pyinstaller.py --noconfirm --clean --name pipeextract --console \
  --paths src \
  --collect-all pipeextract \
  app_entry.py
echo "产物在 dist/pipeextract 。macOS / Windows 未构建、未测试。"
