[CmdletBinding()]
param(
    [string]$Python = "3.12"
)

$ErrorActionPreference = "Stop"
$PluginRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$WorkerRoot = Join-Path $PluginRoot "worker"
$CacheDir = Join-Path $PluginRoot "runtime\uv-cache"

uv sync --project $WorkerRoot --python $Python --frozen --cache-dir $CacheDir
if ($LASTEXITCODE -ne 0) {
    throw "uv sync worker 失败，退出码：$LASTEXITCODE"
}

$WorkerPython = Join-Path $WorkerRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $WorkerPython -PathType Leaf)) {
    throw "worker Python 不存在：$WorkerPython"
}

@'
from importlib.metadata import version
import numpy

print(f"dghs-imgutils={version('dghs-imgutils')}")
print(f"numpy={numpy.__version__}")
'@ | & $WorkerPython -
if ($LASTEXITCODE -ne 0) {
    throw "worker import 冒烟失败，退出码：$LASTEXITCODE"
}

Write-Host "CCIP worker 已安装：$WorkerPython"
