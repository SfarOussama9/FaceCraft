# Keep a long training run alive on a Windows laptop: if the process dies (GPU driver reset, crash),
# wait a minute and start it again. The training scripts resume from <out_dir>/last.pt automatically,
# so each restart loses at most the steps since the last checkpoint (2k steps, ~15 min).
#
#   powershell -ExecutionPolicy Bypass -File scripts\train_until_done.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\train_until_done.ps1 -Module training.train_gan -Config configs/gan.yaml
#
# Exit code 75 = planned restart (the trainer stops after each sample grid to get clean GPU memory, see
# RestartRequested in training/train_diffusion.py): started again at once, not counted as a failure.
# Stops when the script exits normally (exit code 0 = training finished) or after MaxRestarts failures.
# Every start and exit is logged to outputs_<name>.watchdog.log; training output goes to outputs_<name>.log.
param(
    [string]$Module = "training.train_diffusion",
    [string]$Config = "configs/diffusion.yaml",
    [string]$Python = "C:\Users\oussa\venvs\facecraft\Scripts\python.exe",
    [int]$MaxRestarts = 20,
    [int]$WaitSeconds = 60
)
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$name = ($Module -split "\.")[-1] -replace "^train_", ""
$log = Join-Path $repo "outputs_$name.log"
$watchdog = Join-Path $repo "outputs_$name.watchdog.log"

$failures = 0
while ($true) {
    Add-Content $watchdog "$(Get-Date -Format s) start (failures so far: $failures)"
    # Append, don't overwrite: the log keeps every session. stderr goes to the same file.
    & cmd /c "`"$Python`" -m $Module --config $Config >> `"$log`" 2>&1"
    $code = $LASTEXITCODE
    Add-Content $watchdog "$(Get-Date -Format s) exited with code $code"
    if ($code -eq 0) {
        Add-Content $watchdog "$(Get-Date -Format s) finished"
        exit 0
    }
    if ($code -eq 75) { continue }             # planned restart after a sample grid
    $failures++
    if ($failures -gt $MaxRestarts) {
        Add-Content $watchdog "$(Get-Date -Format s) giving up after $MaxRestarts restarts"
        exit 1
    }
    Start-Sleep -Seconds $WaitSeconds          # give the GPU driver time to recover after a reset
}
