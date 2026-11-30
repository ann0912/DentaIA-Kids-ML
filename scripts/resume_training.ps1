# DentaIA Kids ML — Resume a specific training run
# Finds the latest checkpoint for a module and resumes.
# Usage:
#   .\scripts\resume_training.ps1 -Module dentatoothseg
#   .\scripts\resume_training.ps1 -Module dentatoothseg -Config configs/iop_v1.toml
param(
    [Parameter(Mandatory=$true)]
    [string]$Module,
    [string]$Config = ""
)

$PYTHON = ".\.venv\Scripts\python.exe"
$LOG_DIR = "logs"
New-Item -ItemType Directory -Force $LOG_DIR | Out-Null
$TIMESTAMP = Get-Date -Format "yyyyMMdd_HHmmss"

Write-Host "=== Resume training: $Module ==="

# If no config specified, read from training_pipeline.toml
if (-not $Config) {
    $Config = & $PYTHON -B -c "
import tomllib, sys
cfg = tomllib.loads(open('configs/training_pipeline.toml').read())
mod = cfg.get('modules', {}).get('$Module', {})
c = mod.get('config', '')
print(c)
"
    Write-Host "Config from pipeline: $Config"
}

if (-not $Config -or -not (Test-Path $Config)) {
    Write-Host "ERROR: No config found for module $Module"
    exit 1
}

# Find run_id and latest checkpoint
$RunId = & $PYTHON -B -c "
import tomllib
cfg = tomllib.loads(open('$Config').read())
print(cfg.get('run_id', ''))
"

Write-Host "Run ID: $RunId"

$RunDir = "runs\$RunId"
if (-not (Test-Path $RunDir)) {
    Write-Host "No run directory found at $RunDir — starting fresh"
    & $PYTHON -B scripts/train.py --experiment $Config 2>&1 | Tee-Object -FilePath "$LOG_DIR\train_${Module}_$TIMESTAMP.txt"
    exit $LASTEXITCODE
}

# Find latest checkpoint
$Latest = Get-ChildItem "$RunDir\step-*.pt" -ErrorAction SilentlyContinue |
          Sort-Object Name -Descending |
          Select-Object -First 1

if ($Latest) {
    Write-Host "Resuming from: $($Latest.FullName)"
    & $PYTHON -B scripts/train.py --experiment $Config --resume $Latest.FullName 2>&1 |
      Tee-Object -FilePath "$LOG_DIR\train_${Module}_$TIMESTAMP.txt"
} else {
    Write-Host "No checkpoint found — starting fresh"
    & $PYTHON -B scripts/train.py --experiment $Config 2>&1 |
      Tee-Object -FilePath "$LOG_DIR\train_${Module}_$TIMESTAMP.txt"
}

exit $LASTEXITCODE
