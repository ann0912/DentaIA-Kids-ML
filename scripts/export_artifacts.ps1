# DentaIA Kids ML — Export run artifacts to a dated archive
# Creates a zip of runs/{run_id}/results.json + checkpoints for a given module.
# Usage:
#   .\scripts\export_artifacts.ps1 -RunId orch-smoke-v1
#   .\scripts\export_artifacts.ps1 -All
param(
    [string]$RunId = "",
    [switch]$All
)

$PYTHON = ".\.venv\Scripts\python.exe"
$TIMESTAMP = Get-Date -Format "yyyyMMdd_HHmmss"
$EXPORT_DIR = "exports"
New-Item -ItemType Directory -Force $EXPORT_DIR | Out-Null

function Export-Run {
    param([string]$id)
    $src = "runs\$id"
    if (-not (Test-Path $src)) { Write-Host "Skip $id — directory not found"; return }
    $dst = "$EXPORT_DIR\${id}_$TIMESTAMP"
    New-Item -ItemType Directory -Force $dst | Out-Null
    Copy-Item "$src\results.json" $dst -ErrorAction SilentlyContinue
    Copy-Item "$src\config.json" $dst -ErrorAction SilentlyContinue
    # Copy checkpoints
    Get-ChildItem "$src\step-*.pt" | Copy-Item -Destination $dst
    # Zip
    Compress-Archive -Path $dst -DestinationPath "$dst.zip" -Force
    Remove-Item $dst -Recurse -Force
    Write-Host "Exported: $dst.zip"
}

if ($All) {
    Get-ChildItem "runs" -Directory | ForEach-Object { Export-Run $_.Name }
} elseif ($RunId) {
    Export-Run $RunId
} else {
    Write-Host "Usage: export_artifacts.ps1 -RunId <id> OR -All"
    exit 1
}
