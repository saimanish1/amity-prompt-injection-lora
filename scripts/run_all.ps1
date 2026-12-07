# Overnight queue: every model one after another on the single GPU, then the report.
# A failed model is logged and the queue moves on.
# Usage: .\scripts\run_all.ps1                     (all four)
#        .\scripts\run_all.ps1 qwen3.5-2b gemma4-e4b  (subset)
param([string[]]$Models = @("qwen3.5-0.8b", "qwen3.5-2b", "qwen3.5-4b", "gemma4-e4b"))

Set-Location (Split-Path $PSScriptRoot -Parent)
New-Item -ItemType Directory -Force logs | Out-Null
$summary = "logs\run_all-$(Get-Date -Format yyyyMMdd-HHmm).log"
"run_all started $(Get-Date -Format s) models: $($Models -join ', ')" | Tee-Object -FilePath $summary

foreach ($m in $Models) {
    $t0 = Get-Date
    try {
        & "$PSScriptRoot\run_model.ps1" -Model $m
        "OK     $m  $([math]::Round(((Get-Date) - $t0).TotalMinutes, 1)) min" | Tee-Object -FilePath $summary -Append
    } catch {
        "FAILED $m  $([math]::Round(((Get-Date) - $t0).TotalMinutes, 1)) min  $($_.Exception.Message)" | Tee-Object -FilePath $summary -Append
    }
}

& ".\.venv\Scripts\python.exe" src\report.py 2>&1 | Tee-Object -FilePath $summary -Append
"run_all finished $(Get-Date -Format s)" | Tee-Object -FilePath $summary -Append
