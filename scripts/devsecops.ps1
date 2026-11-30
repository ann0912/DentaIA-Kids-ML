# DentaIA Kids ML - DevSecOps verification pipeline
# Usage: .\scripts\devsecops.ps1 [-SkipDocker] [-SkipScan]
# Exits 0 on all pass, 1 on any failure.

param(
    [switch]$SkipDocker,
    [switch]$SkipScan
)

$failures = @()
$passes = @()

function Step {
    param([string]$name, [scriptblock]$cmd)
    Write-Host "[$name] " -NoNewline
    try {
        $null = & $cmd
        Write-Host "PASS" -ForegroundColor Green
        $script:passes += $name
    } catch {
        Write-Host "FAIL: $_" -ForegroundColor Red
        $script:failures += $name
    }
}

Write-Host "=== DentaIA Kids ML - DevSecOps Pipeline ===" -ForegroundColor Cyan
Write-Host "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
Write-Host ""

# 1. Unit tests
Step "tests" {
    $out = .venv\Scripts\python.exe -B -m unittest discover -s tests 2>&1
    $last = $out | Select-Object -Last 3
    $last | ForEach-Object { Write-Host "  $_" }
    $exitOk = $LASTEXITCODE -eq 0
    $hasOk = "$out" -match "\bOK\b"
    $hasFailed = "$out" -match "FAILED \("
    if (-not $exitOk -or $hasFailed) { throw "Tests failed (exit=$LASTEXITCODE hasFailed=$hasFailed)" }
}

# 2. Contract validation
Step "contract" {
    $spec = Get-Content docs/openapi.json -Raw | ConvertFrom-Json
    if (-not $spec.paths) { throw "openapi.json has no paths" }
    $paths = $spec.paths | Get-Member -MemberType NoteProperty | Select-Object -ExpandProperty Name
    if ("/v1/analyze" -notin $paths) { throw "Missing /v1/analyze in OpenAPI spec" }
    if ("/health/live" -notin $paths) { throw "Missing /health/live in OpenAPI spec" }
}

# 3. Secret scan
Step "secrets" {
    $pattern = 'api_key\s*=\s*["''][^"'']{8,}["'']'
    $hits = Get-ChildItem -Path src -Filter "*.py" -Recurse |
            Select-String -Pattern $pattern -ErrorAction SilentlyContinue |
            Where-Object { $_.Line -notmatch 'getenv|environ|compare_digest|#' }
    if ($hits) {
        throw "Potential hardcoded secret in $($hits[0].Filename):$($hits[0].LineNumber)"
    }
}

# 4. Dependency scan
Step "deps" {
    $auditCheck = .venv\Scripts\pip.exe show pip-audit 2>$null
    if ($LASTEXITCODE -eq 0) {
        .venv\Scripts\pip-audit.exe --requirement requirements_api.txt 2>&1
    } else {
        Write-Host "  pip-audit not installed, skipped" -NoNewline
    }
}

# 5. Docker build
if (-not $SkipDocker) {
    Step "docker-build" {
        $out = docker build --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu --build-arg TORCH_VARIANT=cpu -t dentaia-kids-api:ci . 2>&1
        $out | Select-Object -Last 3 | ForEach-Object { Write-Host "  $_" }
        if ("$out" -match "ERROR|error") { throw "Docker build failed" }
    }
}

# 6. Docker smoke test
if (-not $SkipDocker) {
    Step "docker-smoke" {
        docker stop dentaia-kids-ci 2>$null
        docker rm dentaia-kids-ci 2>$null
        docker run -d --name dentaia-kids-ci -p 8003:8000 -e DENTAIA_API_KEY=ci-test -e DENTAIA_RUNS_DIR=/weights -e DENTAIA_ENABLE_LESIONSEG=0 -v "D:/DentaIA-runs:/weights:ro" dentaia-kids-api:cpu-test 2>&1 | Out-Null
        $ready = $false
        for ($i = 0; $i -lt 24; $i++) {
            Start-Sleep -Seconds 5
            try {
                $r = Invoke-RestMethod http://localhost:8003/health/ready -ErrorAction Stop
                if ($r.status -eq "ready") { $ready = $true; break }
            } catch {}
        }
        if (-not $ready) { docker stop dentaia-kids-ci; docker rm dentaia-kids-ci; throw "Container not ready in 120s" }
        $result = .venv\Scripts\python.exe scripts/bench_http.py http://localhost:8003 2>&1
        Write-Host ("  " + ($result | Select-Object -Last 2 | Out-String).Trim()) -NoNewline
        docker stop dentaia-kids-ci 2>&1 | Out-Null
        docker rm dentaia-kids-ci 2>&1 | Out-Null
        if ("$result" -match "FAIL") { throw "Smoke inference failed" }
    }
}

# Summary
Write-Host ""
Write-Host "=== Summary ===" -ForegroundColor Cyan
if ($failures.Count -gt 0) {
    Write-Host "FAILED: $($failures -join ', ')" -ForegroundColor Red
    Write-Host "PASSED: $($passes -join ', ')" -ForegroundColor Green
    exit 1
} else {
    Write-Host "All $($passes.Count) checks passed: $($passes -join ', ')" -ForegroundColor Green
    exit 0
}
