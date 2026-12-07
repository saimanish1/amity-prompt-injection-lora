# Full pipeline for one model. Safe to re-run: evaluation skips finished splits.
# Usage: .\scripts\run_model.ps1 qwen3.5-2b
param([Parameter(Mandatory = $true)][string]$Model)

$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = ".\.venv\Scripts\python.exe"
New-Item -ItemType Directory -Force logs | Out-Null
$log = "logs\$Model-$(Get-Date -Format yyyyMMdd-HHmm).log"

function Step($name, [string[]]$cmd) {
    "=== $name $(Get-Date -Format s)" | Tee-Object -FilePath $log -Append
    & $py @cmd 2>&1 | Tee-Object -FilePath $log -Append
    if ($LASTEXITCODE -ne 0) { throw "$name failed (exit $LASTEXITCODE), see $log" }
}

if (-not (Test-Path "data\train.jsonl")) { Step "build data" @("src\build_data.py") }
Step "baseline eval"        @("src\evaluate.py", "--model", $Model, "--stage", "base")
Step "prompt defense eval"  @("src\evaluate.py", "--model", $Model, "--stage", "base", "--defense", "warn", "--splits", "test_seen", "test_unseen", "test_benign")
Step "classifier baseline"  @("src\classifier_baseline.py", "--model", $Model)
if (-not (Test-Path "data\targets_$Model.jsonl")) { Step "make targets" @("src\make_targets.py", "--model", $Model) }
foreach ($method in "sft", "dpo") {
    if (-not (Test-Path "outputs\$Model-$method\adapter")) { Step "train $method" @("src\train.py", "--model", $Model, "--method", $method) }
    Step "eval $method" @("src\evaluate.py", "--model", $Model, "--stage", $method)
}
"=== DONE $(Get-Date -Format s)" | Tee-Object -FilePath $log -Append
