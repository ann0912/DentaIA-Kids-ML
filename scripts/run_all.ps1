# DentaIA Kids ML — Autonomous orchestration script
# Runs in a normal PowerShell terminal without requiring Claude.
# Usage:
#   .\scripts\run_all.ps1              # run all eligible modules
#   .\scripts\run_all.ps1 -DryRun      # plan only
#   .\scripts\run_all.ps1 -Module dentatoothseg
#   .\scripts\run_all.ps1 -Verify      # only run verify_all
#   .\scripts\run_all.ps1 -Evaluate    # run evaluate_all
param(
    [switch]$DryRun,
    [string]$Module = "",
    [switch]$Verify,
    [switch]$Evaluate
)

$ErrorActionPreference = "Stop"
$PYTHON = ".\.venv\Scripts\python.exe"
$TIMESTAMP = Get-Date -Format "yyyyMMdd_HHmmss"
$LOG_DIR = "logs"
New-Item -ItemType Directory -Force $LOG_DIR | Out-Null

function Write-Log {
    param([string]$msg)
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    $line = "[$ts] $msg"
    Write-Host $line
    Add-Content -Path "$LOG_DIR\run_all_$TIMESTAMP.log" -Value $line
}

Write-Log "=== DentaIA Kids ML — run_all.ps1 ==="
Write-Log "Python: $PYTHON"

# 1. Verify prerequisites
Write-Log "Checking prerequisites..."
& $PYTHON -B -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'; free,total=torch.cuda.mem_get_info(0); print(f'VRAM free: {free/2**20:.0f} MiB / {total/2**20:.0f} MiB')" 2>&1 | Write-Log
if ($LASTEXITCODE -ne 0) { Write-Log "ERROR: Prerequisites check failed"; exit 1 }

# 2. Verify all modules
Write-Log "Verifying all modules..."
$verify_log = "$LOG_DIR\verify_$TIMESTAMP.txt"
& $PYTHON -B scripts/verify_all.py 2>&1 | Tee-Object -FilePath $verify_log | ForEach-Object { Write-Log $_ }
if ($LASTEXITCODE -ne 0) { Write-Log "ERROR: verify_all.py failed"; exit 1 }

if ($Verify) { Write-Log "Done (--Verify only)."; exit 0 }

# 3. Evaluate only
if ($Evaluate) {
    Write-Log "Running evaluate_all.py..."
    $eval_log = "$LOG_DIR\evaluate_$TIMESTAMP.txt"
    & $PYTHON -B scripts/evaluate_all.py 2>&1 | Tee-Object -FilePath $eval_log | ForEach-Object { Write-Log $_ }
    Write-Log "Done. See $eval_log"
    exit $LASTEXITCODE
}

# 4. Run training orchestrator
Write-Log "Starting training orchestrator..."
$train_log = "$LOG_DIR\train_$TIMESTAMP.txt"
$args_list = @("-B", "scripts/train_all.py")
if ($DryRun) { $args_list += "--dry-run" }
if ($Module) { $args_list += @("--module", $Module) }

& $PYTHON @args_list 2>&1 | Tee-Object -FilePath $train_log | ForEach-Object { Write-Log $_ }
$exit_code = $LASTEXITCODE

Write-Log "Training completed with exit code $exit_code"
Write-Log "Log: $train_log"

# 5. Post-training verify
if ($exit_code -eq 0) {
    Write-Log "Post-training verification..."
    & $PYTHON -B scripts/verify_all.py 2>&1 | ForEach-Object { Write-Log $_ }
}

exit $exit_code
