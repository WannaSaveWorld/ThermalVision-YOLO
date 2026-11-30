param([switch]$Once, [int]$RefreshSeconds = 3)

$projectRoot = Split-Path -Parent $PSScriptRoot
$statusPath = Join-Path $projectRoot 'outputs\optimized\status.json'
$ErrorActionPreference = 'Stop'

function Read-JsonFile([string]$Path) {
    try { Get-Content -LiteralPath $Path -Raw | ConvertFrom-Json }
    catch { return $null }
}

do {
    $status = Read-JsonFile $statusPath
    if (-not $Once) { Clear-Host }
    Write-Host 'ThermalVision-YOLO | Live training monitor' -ForegroundColor Cyan
    Write-Host 'Refresh: 3 seconds. Ctrl+C closes this monitor; training continues.'
    if ($null -eq $status) {
        Write-Host 'Waiting for training status...'
    } else {
        Write-Host ('State: {0} | Current model: {1}' -f $status.state, $status.current)
        if ($status.phase) { Write-Host ('Phase: {0}' -f $status.phase) -ForegroundColor Cyan }
        foreach ($modelName in @('flir', 'rgbt')) {
            $runRoot = Join-Path $projectRoot ('outputs\optimized-' + $modelName)
            $progressFile = Get-ChildItem -LiteralPath $runRoot -Filter progress.json -Recurse -ErrorAction SilentlyContinue |
                Sort-Object LastWriteTime -Descending | Select-Object -First 1
            if ($null -eq $progressFile) {
                Write-Host ("`n{0}: waiting for first completed epoch + validation" -f $modelName.ToUpper())
                continue
            }
            $progress = Read-JsonFile $progressFile.FullName
            if ($null -eq $progress) { continue }
            $fraction = [Math]::Min([double]1, ([double]$progress.epoch / [double]$progress.target_epochs))
            $filled = [int][Math]::Floor($fraction * 30)
            $bar = ('#' * $filled) + ('-' * (30 - $filled))
            Write-Host ("`n{0}: [{1}] {2:P0} | Epoch {3}/{4}" -f $modelName.ToUpper(), $bar, $fraction, $progress.epoch, $progress.target_epochs) -ForegroundColor Green
            Write-Host ('Images: {0} | Loss: {1:N4} | Best validation mAP50-95: {2:P2}' -f $progress.images, $progress.latest.loss, $progress.best_metric)
            Write-Host ('Last epoch training: {0:N1} min | Best epoch: {1}' -f ($progress.latest.seconds / 60), $progress.best_epoch)
            if ($progress.epoch -lt $progress.target_epochs) {
                $leftMinutes = ($progress.target_epochs - $progress.epoch) * $progress.latest.seconds / 60
                Write-Host ('Approx remaining training: {0:N0} min + validation time' -f $leftMinutes)
            }
        }
        $workers = @(Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" -ErrorAction SilentlyContinue |
            Where-Object { $_.CommandLine -like '*scripts*train_optimized.py*' -or $_.CommandLine -like '*scripts*finalize_optimized.py*' })
        Write-Host ("`nActive worker processes: {0}" -f $workers.Count)
        if ($status.state -in @('failed', 'evaluation_failed')) {
            Write-Host $status.error -ForegroundColor Red
        } elseif ($status.state -eq 'running' -and $workers.Count -eq 0) {
            Write-Host 'Worker not detected. Inspect work\optimized_training.err.log.' -ForegroundColor Yellow
        }
    }
    Write-Host "`nProgress updates after each epoch AND validation, not every batch."
    if (-not $Once) { Start-Sleep -Seconds ([Math]::Max(1, $RefreshSeconds)) }
} while (-not $Once)
