# 必须在 Windows x64 上执行。不能用当前 Linux 目录包代替 Windows 安装包。
# 需要已安装 Python 3.11、3.12 或 3.13。优先 py -3.11。脚本只创建 .venv 和 dist\，不改点云。
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
$py = $env:PYTHON
if (-not $py) {
  $py = (Get-Command py -ErrorAction SilentlyContinue)
  if ($py) { $py = "py -3.11" } else { $py = "python" }
}
if ($py -eq "py -3.11") {
  py -3.11 -m venv .venv
} else {
  & $py -m venv .venv
}
.\.venv\Scripts\python -c "import sys; raise SystemExit(0 if (3,11) <= sys.version_info < (3,14) else f'need Python 3.11-3.13, got {sys.version}')"
.\.venv\Scripts\python -m pip install -r requirements-dev.txt
$env:PYTHONPATH = "src"
$commit = .\.venv\Scripts\python -m pipeextract.bundle_meta resolve-commit
if ($LASTEXITCODE -ne 0) { throw "需要 PIPEEXTRACT_COMMIT 或 git 提交号，不能写成 unknown" }
Copy-Item src\pipeextract\_stamped_commit.py src\pipeextract\_stamped_commit.py.bak
try {
  .\.venv\Scripts\python -m pipeextract.bundle_meta write-stamp --commit $commit
  .\.venv\Scripts\python scripts\run_pyinstaller.py --version
  if ($LASTEXITCODE -ne 0) { throw "PyInstaller --version failed" }
  .\.venv\Scripts\python scripts\run_pyinstaller.py --noconfirm --clean --name pipeextract --windowed --paths src app_entry.py
  if ($LASTEXITCODE -ne 0) { throw "PyInstaller build failed" }
} finally {
  Move-Item -Force src\pipeextract\_stamped_commit.py.bak src\pipeextract\_stamped_commit.py
}
Write-Host "产物: dist\pipeextract\pipeextract.exe 。请在本机打开并读一份 LAS。未在此环境验证。"
