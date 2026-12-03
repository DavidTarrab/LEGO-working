[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$OutputDirectory,
    [Parameter(Mandatory)][string]$GameExe,
    [string]$ServerUri = 'http://127.0.0.1:8080',
    [ValidateRange(1,3600)][int]$Seconds = 30,
    [ValidateRange(1,6000)][int]$APM = 100,
    [ValidateRange(1,2048)][int]$Tokens = 16,
    [ValidateRange(0,2048)][int]$DiffusionSteps = 0,
    [string]$PresentMon,
    [switch]$SkipPresentMon,
    [string]$Purpose = 'preliminary external contention validation',
    [string]$Map = '/Game/ThirdPersonBP/Maps/ThirdPersonExampleMap',
    [ValidateSet('legacy-game-mode','world-subsystem')][string]$CaptureController = 'legacy-game-mode',
    [ValidateRange(5,120)][int]$SceneWarmup = 20,
    [ValidateRange(50,200)][int]$ScreenPercentage = 100,
    [float]$CameraYawRate = 0,
    [int]$ResX = 1920,
    [int]$ResY = 1080,
    [int]$FPS = 60,
    [ValidateRange(0,30)][int]$ArrivalOffsetSeconds=0,
    [string]$WorkloadFile,
    [ValidateRange(0,3600000)][double]$DeadlineMs = 0,
    [int]$CaseOrderSeed,
    [string]$TemplateDate,
    [ValidateSet('legacy-compat','model-chat')][string]$PromptFormat = 'legacy-compat'
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'Enter-LegoDllmEnvironment.ps1')
$root = [IO.Path]::GetFullPath($OutputDirectory)
$GameExe = [IO.Path]::GetFullPath($GameExe)
if (Test-Path -LiteralPath $root) { throw 'Choose a new output directory; failed trials are retained.' }
if (!(Test-Path -LiteralPath $GameExe)) { throw 'Game binary missing.' }
if (!$SkipPresentMon) {
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent()
    if (!([Security.Principal.WindowsPrincipal]::new($identity)).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
        throw 'Windows ETW frame capture requires an Administrator PowerShell terminal.'
    }
}
if (!$PresentMon) { $PresentMon = Join-Path $legoStorage 'tools\PresentMon-2.6.0-x64.exe' }
$ServerUri = $ServerUri.TrimEnd('/')
$health = Invoke-RestMethod "$ServerUri/health" -TimeoutSec 15
if ($health.status -ne 'ok') { throw 'Server not ready.' }
$null = New-Item -ItemType Directory -Path $root
$trial = Join-Path $root 'trial'
$run = Join-Path $trial 'llm\external'
$gameProcess = $null
$clientProcess = $null
try {
    # Retain the actual external warmup; the client counts only this matching record.
    $warmupRecord = Join-Path $root 'warmup.json'
    $requestOptions=@('--prompt-format',$PromptFormat)
    if ($DeadlineMs -gt 0) {$requestOptions+=@('--deadline-ms',$DeadlineMs)}
    if ($PSBoundParameters.ContainsKey('CaseOrderSeed')) {$requestOptions+=@('--case-order-seed',$CaseOrderSeed)}
    if ($TemplateDate) {$requestOptions+=@('--template-date',('"'+$TemplateDate+'"'))}
    if ($WorkloadFile) {$requestOptions+=@('--workload-file',('"'+[IO.Path]::GetFullPath($WorkloadFile)+'"'))}
    if ($DiffusionSteps) {$requestOptions+=@('--steps',$DiffusionSteps)}
    $warmupArgs=@(('"'+(Join-Path $legoRoot 'dllm\measure_http.py')+'"'),'--server',$ServerUri,'--tokens',$Tokens,
        '--output-dir',('"'+(Join-Path $root 'warmup-preparation')+'"'),'--warmup-output',('"'+$warmupRecord+'"'))+$requestOptions
    $warmupProcess=Start-Process -FilePath $env:LEGO_PYTHON -WindowStyle Hidden -PassThru -ArgumentList $warmupArgs `
        -RedirectStandardOutput (Join-Path $root 'warmup.stdout.log') -RedirectStandardError (Join-Path $root 'warmup.stderr.log')
    try {$null=$warmupProcess.Handle; if(!$warmupProcess.WaitForExit(300000)){Stop-Process -Id $warmupProcess.Id;throw 'External warmup timed out.'};$warmupProcess.Refresh();if($warmupProcess.ExitCode -ne 0){throw 'External warmup preparation failed.'}} finally {$warmupProcess.Dispose()}
    $launch = @('-NoProfile','-ExecutionPolicy','Bypass','-File',('"'+(Join-Path $PSScriptRoot 'Run-LegoTrial.ps1')+'"'),
        '-OutputDirectory',('"'+$trial+'"'),'-GameExe',('"'+$GameExe+'"'),'-Mode','RenderOnly',
        '-Seconds',($Seconds+60),'-APM',$APM,'-PresentMon',('"'+$PresentMon+'"'),'-Purpose',('"'+$Purpose+'"'),
        '-Map',$Map,'-CaptureController',$CaptureController,'-SceneWarmup',$SceneWarmup,'-ScreenPercentage',$ScreenPercentage,
        '-CameraYawRate',$CameraYawRate,'-ResX',$ResX,'-ResY',$ResY,'-FPS',$FPS)
    if ($SkipPresentMon) { $launch += '-SkipPresentMon' }
    else { $launch += @('-PresentMonV2','-WprPresent') }
    $gameProcess = Start-Process -FilePath (Join-Path $PSHOME 'powershell.exe') -WindowStyle Hidden -PassThru -ArgumentList $launch `
        -RedirectStandardOutput (Join-Path $root 'game-runner.stdout.log') -RedirectStandardError (Join-Path $root 'game-runner.stderr.log')
    $null = $gameProcess.Handle
    $deadline = [DateTime]::UtcNow.AddSeconds(30)
    while (!(Test-Path -LiteralPath $trial)) {
        if ($gameProcess.HasExited -or [DateTime]::UtcNow -ge $deadline) { throw 'Game runner failed before creating capture directory.' }
        Start-Sleep -Milliseconds 50
    }
    $clientArgs = @(('"'+(Join-Path $legoRoot 'dllm\measure_http.py')+'"'), '--server',$ServerUri,
        '--output-dir',('"'+$run+'"'),'--seconds',$Seconds,'--apm',$APM,'--tokens',$Tokens,'--warmup','0',
        '--window-file',('"'+(Join-Path $trial 'render\measurement.json')+'"'),'--require-focus-gate',
        '--warmup-record',('"'+$warmupRecord+'"'))+$requestOptions
    if($ArrivalOffsetSeconds){$clientArgs+=@('--arrival-offset-seconds',[string]$ArrivalOffsetSeconds)}
    $clientProcess = Start-Process -FilePath $env:LEGO_PYTHON -WindowStyle Hidden -PassThru -ArgumentList $clientArgs `
        -RedirectStandardOutput (Join-Path $root 'client.stdout.log') -RedirectStandardError (Join-Path $root 'client.stderr.log')
    $null = $clientProcess.Handle
    $deadline = [DateTime]::UtcNow.AddSeconds($Seconds + 300)
    while (!$clientProcess.WaitForExit(1000)) {
        if ($gameProcess.HasExited -or [DateTime]::UtcNow -ge $deadline) { throw 'Game ended or client timed out before request collection finished.' }
    }
    $clientProcess.Refresh()
    if ($clientProcess.ExitCode -ne 0) { throw 'External client failed; inspect client.stderr.log.' }
    while (!$gameProcess.WaitForExit(1000)) {
        if ([DateTime]::UtcNow -ge $deadline) { throw 'Game/capture runner timed out.' }
    }
    $gameProcess.Refresh()
    if ($gameProcess.ExitCode -ne 0) { throw 'Game/capture runner failed; inspect runner logs.' }
    $window = Get-Content (Join-Path $run 'measurement.json') -Raw | ConvertFrom-Json
    $gameWindow = Get-Content (Join-Path $trial 'render\measurement.json') -Raw | ConvertFrom-Json
    if (!$window.complete -or !$gameWindow.complete -or
        [Int64]$window.start_qpc_ticks -lt [Int64]$gameWindow.start_qpc_ticks -or
        [Int64]$window.end_qpc_ticks -gt [Int64]$gameWindow.end_qpc_ticks) { throw 'Game did not cover the complete inference interval and drain.' }
    Copy-Item -LiteralPath (Join-Path $trial 'gpu.csv') -Destination (Join-Path $run 'gpu.csv')
    $meta = Get-Content (Join-Path $trial 'experiment.json') -Raw | ConvertFrom-Json
    $meta.mode = 'ExternalUnrestricted'
    $meta | Add-Member -NotePropertyName external_server_health -NotePropertyValue $health
    $meta | Add-Member -NotePropertyName game_sha256 -NotePropertyValue (Get-FileHash -LiteralPath $GameExe -Algorithm SHA256).Hash
    $meta | ConvertTo-Json -Depth 20 | Set-Content (Join-Path $trial 'experiment.json') -Encoding UTF8
    if (!$SkipPresentMon) {
        & node (Join-Path $PSScriptRoot 'Select-LegoMeasurement.mjs') (Join-Path $trial 'frames-raw.csv') (Join-Path $run 'measurement.json') (Join-Path $trial 'frames.csv') $meta.game_process_id
        if ($LASTEXITCODE) { throw 'Inference-window frame crop failed.' }
    }
    & node (Join-Path $PSScriptRoot 'Analyze-ConcurrentRun.mjs') $trial --fps $FPS --gpu-utc-offset $meta.gpu_utc_offset
    if ($LASTEXITCODE) { throw 'External trial analysis failed.' }
    & node (Join-Path $PSScriptRoot 'Audit-LegoExternalBatch.mjs') --focus $trial (Join-Path $root 'focus-audit.json')
    if ($LASTEXITCODE) { throw 'Fixed-window focus audit failed.' }
    $focusValid = (Get-Content (Join-Path $root 'focus-audit.json') -Raw | ConvertFrom-Json).eligible
    $responses=Get-Content -LiteralPath (Join-Path $run 'summary.json') -Raw | ConvertFrom-Json
    @{success=$true; capture_valid=(-not $SkipPresentMon); sampled_focus_valid=$focusValid;
      valid_for_frame_comparison=(!$SkipPresentMon -and $focusValid); purpose=$Purpose;
      valid_for_quality_qualified_apm=(!$SkipPresentMon -and $focusValid -and $responses.success -eq $true -and ($responses.actions+$responses.skipped_arrivals) -eq $responses.offered_arrivals);
      valid_for_completed_response_comparison=(!$SkipPresentMon -and $focusValid -and $responses.complete_response_comparison_eligible -eq $true);
      interpretation='unrestricted co-location; not game-controlled diffusion scheduling'} |
        ConvertTo-Json | Set-Content (Join-Path $root 'status.json') -Encoding UTF8
} catch {
    @{success=$false; error=$_.Exception.Message; purpose=$Purpose} | ConvertTo-Json |
        Set-Content (Join-Path $root 'status.json') -Encoding UTF8
    throw
} finally {
    if ($clientProcess) {
        if (!$clientProcess.HasExited) { Stop-Process -Id $clientProcess.Id }
        $clientProcess.Dispose()
    }
    if ($gameProcess) {
        if (!$gameProcess.HasExited) {
            # Let the owning runner stop its own ETW session and child game.
            # Killing its PowerShell process would skip its cleanup block.
            if (Test-Path -LiteralPath $trial) { Set-Content -LiteralPath (Join-Path $trial 'CANCEL') -Value 'external trial cancelled' }
            if (!$gameProcess.WaitForExit(15000)) { Write-Warning "Capture runner PID $($gameProcess.Id) is still performing cleanup; inspect its logs." }
        }
        $gameProcess.Dispose()
    }
}
