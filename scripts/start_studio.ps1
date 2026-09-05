param(
    [Parameter(Mandatory=$true)][string]$Config,
    [string]$Workspace = "runtime/studio",
    [int]$Port = 7999
)
$ErrorActionPreference = "Stop"
$pluginRoot = Split-Path -Parent $PSScriptRoot
$coreRoot = Join-Path $pluginRoot "core"
if (-not (Test-Path -LiteralPath (Join-Path $coreRoot "persona_identity/web.py"))) {
    throw "Initialize the pinned core submodule before starting the studio."
}
$configPath = (Resolve-Path -LiteralPath $Config).Path
$workspacePath = if ([IO.Path]::IsPathRooted($Workspace)) { $Workspace } else { Join-Path $pluginRoot $Workspace }
& uv run --project $coreRoot --extra web persona-identity serve --config $configPath --workspace $workspacePath --port $Port
exit $LASTEXITCODE
