[CmdletBinding()]
param(
    [string]$Python = "3.12"
)

$ErrorActionPreference = "Stop"
$PluginRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$CoreBootstrap = Join-Path $PluginRoot "core\scripts\bootstrap_worker.ps1"

if (-not (Test-Path -LiteralPath $CoreBootstrap -PathType Leaf)) {
    throw "核心 submodule 未初始化。请先执行 git submodule update --init --recursive。"
}

& $CoreBootstrap -Python $Python
if ($LASTEXITCODE -ne 0) {
    throw "核心 worker 安装失败，退出码：$LASTEXITCODE"
}
