[CmdletBinding()]
param(
    [ValidateRange(10,600)][int]$Seconds = 360,
    [ValidateRange(1,6000)][int]$APM = 1,
    [ValidateRange(1,5)][int]$Repetitions = 2,
    [string]$OutputDirectory,
    [string]$ValidationDirectory,
    [string]$GameExe,
    [ValidateSet('llama-cpp','pytorch')][string]$DiffusionEngine = 'llama-cpp',
    [string]$NativeModel,
    [string]$NativeBinary,
    [ValidateSet('auto','on','off')][string]$NativeFlashAttention = 'off',
    [ValidateSet('publisher-eager','cpu-route-plan-v1')][string]$BackendVariant = 'publisher-eager',
    [ValidateRange(1,2048)][int]$Tokens = 64,
    [ValidateRange(1,2048)][int]$DiffusionSteps = 64,
    [string]$WorkloadFile,
    [switch]$LegacyCompatibility,
    [string]$Map = '/Game/Maps/Landscape_Map',
    [ValidateSet('legacy-game-mode','world-subsystem')][string]$CaptureController = 'world-subsystem',
    [ValidateRange(5,120)][int]$SceneWarmup = 20,
    [ValidateRange(50,200)][int]$ScreenPercentage = 100,
    [float]$CameraYawRate = 3,
    [int]$ResX = 1920,
    [int]$ResY = 1080
)
$ErrorActionPreference = 'Stop'
$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
if (!([Security.Principal.WindowsPrincipal]::new($identity)).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw 'Run this helper in Administrator PowerShell: Windows ETW frame capture requires elevation.'
}
$source = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
. (Join-Path $source 'tools\Enter-LegoDllmEnvironment.ps1')
$storage = $legoStorage
$env:GIT_CONFIG_COUNT = '1'
$env:GIT_CONFIG_KEY_0 = 'safe.directory'
$env:GIT_CONFIG_VALUE_0 = $source.Replace('\','/')
$sourceDirty=& git -C $source status --porcelain
if ($LASTEXITCODE -or $sourceDirty) {throw 'Commit/review the maintained source before collecting frame comparisons.'}
if (!$LegacyCompatibility -and !$WorkloadFile) {$WorkloadFile=Join-Path $source 'dllm\workloads\fighter_action_reason_v2.json'}
$promptFormat=if ($LegacyCompatibility) {'legacy-compat'} else {'model-chat'}
if ($WorkloadFile) {
    $WorkloadFile=[IO.Path]::GetFullPath($WorkloadFile)
    $cases=(Get-Content -LiteralPath $WorkloadFile -Raw | ConvertFrom-Json).cases
    if ([Math]::Ceiling($Seconds*$APM/60.0) -lt @($cases).Count) {throw 'The arrival window must offer every frozen workload case at least once.'}
}
if (!$GameExe) {throw 'Provide the tested packaged game executable explicitly.'}
if (!$ValidationDirectory) { throw 'Provide the completed clean validation batch directory.' }
$validation = Join-Path $ValidationDirectory 'status.json'
$ready = Get-Content -LiteralPath $validation -Raw | ConvertFrom-Json
if ($ready.success -ne $true) { throw 'The clean correctness/profile batch is not complete; do not overlap its timings.' }
if ($DiffusionEngine -eq 'llama-cpp') {
    if (!$NativeModel) {throw 'Provide the validated native diffusion GGUF explicitly.'}
    if (!$NativeBinary) {$NativeBinary=Join-Path $storage 'build\llama-diffusion\bin\lego-diffusion-worker.exe'}
    $validatedConfig=Get-Content -LiteralPath (Join-Path $ValidationDirectory 'validation.json') -Raw | ConvertFrom-Json
    if ($validatedConfig.success -ne $true -or $validatedConfig.source.dirty -ne $false -or $validatedConfig.protocol -ne 'native-v2-retained-cuda-logit-reference') {throw 'Provide the successful clean native v2 validation.'}
    if ($validatedConfig.tokens -ne $Tokens -or $validatedConfig.steps -ne $DiffusionSteps -or $validatedConfig.model.flash_attention_requested -ne $NativeFlashAttention) {throw 'Native canvas/step/attention settings differ from validation.'}
    if ((Get-FileHash -LiteralPath $NativeModel).Hash -ne $validatedConfig.model_weight_sha256 -or (Get-FileHash -LiteralPath $NativeBinary).Hash -ne $validatedConfig.executable_sha256) {throw 'Native executable or GGUF differs from validation.'}
    foreach($entry in $validatedConfig.build.source_sha256.PSObject.Properties) {
        if ((Get-FileHash -LiteralPath (Join-Path $source ('tools\native-diffusion\'+$entry.Name))).Hash -ne $entry.Value) {throw 'Native source changed after validation.'}
    }
    $validatedLaunch=Get-Content -LiteralPath (Join-Path $ValidationDirectory 'cuda\server-launch.json') -Raw | ConvertFrom-Json
    $expectedDlls=@($validatedLaunch.runtime_file_sha256.PSObject.Properties.Name | Sort-Object)
    $actualDlls=@(Get-ChildItem -LiteralPath (Split-Path $NativeBinary) -Filter '*.dll' | ForEach-Object {$_.Name} | Sort-Object)
    if (!$expectedDlls.Count -or (Compare-Object $expectedDlls $actualDlls)) {throw 'Native runtime DLL set differs from validation.'}
    foreach($entry in $validatedLaunch.runtime_file_sha256.PSObject.Properties) {
        if ((Get-FileHash -LiteralPath (Join-Path (Split-Path $NativeBinary) $entry.Name)).Hash -ne $entry.Value) {throw 'Native runtime DLL changed after validation.'}
    }
    foreach($entry in $validatedLaunch.runtime_environment.PSObject.Properties) {
        if ([string][Environment]::GetEnvironmentVariable($entry.Name,'Process') -cne [string]$entry.Value) {throw 'Native numerical/graph environment differs from validation.'}
    }
    $selectedBackend='llama-cpp-cuda-v1'
    $arServer=Join-Path (Split-Path $NativeBinary) 'llama-server.exe'
} else {
    $validatedConfig = Get-Content -LiteralPath (Join-Path $ValidationDirectory 'profile\config.json') -Raw | ConvertFrom-Json
    if ($validatedConfig.source.dirty -ne $false) { throw 'Validation must record a clean source revision.' }
    $validatedBackend = if ($validatedConfig.model.backend_variant) { $validatedConfig.model.backend_variant } else { 'publisher-eager' }
    if ($validatedBackend -ne $BackendVariant) { throw 'Selected backend differs from the completed validation batch.' }
    if ($validatedConfig.tokens -ne $Tokens -or $validatedConfig.steps -notcontains $DiffusionSteps) {throw 'Canvas length and diffusion steps must match completed CUDA validation.'}
    foreach ($critical in @('runtime.py','moe_routing.py','dllm_server.py')) {
        if ((Get-FileHash -LiteralPath (Join-Path $source ('dllm\'+$critical))).Hash -ne $validatedConfig.source.source_sha256.$critical) {throw 'Inference code changed after validation; repeat the correctness gate.'}
    }
    $selectedBackend=$BackendVariant
    $arServer=Join-Path $storage 'llama-bin\llama-server.exe'
}
if (!$OutputDirectory) { $OutputDirectory = Join-Path (Split-Path $storage) ('runs\dllm-20261123\frames-' + [DateTime]::UtcNow.ToString('yyyyMMdd-HHmmss')) }
if (Test-Path -LiteralPath $OutputDirectory) { throw 'Choose a new capture batch directory.' }
$null = New-Item -ItemType Directory -Path $OutputDirectory
$game = if ($GameExe) { [IO.Path]::GetFullPath($GameExe) } else { Join-Path $storage 'packaged-lego\WindowsNoEditor\DialogueDemo\Binaries\Win64\DialogueDemo.exe' }
$presentMon = Join-Path $storage 'tools\PresentMon-2.6.0-x64.exe'
foreach ($required in @($game, $presentMon, $arServer, (Join-Path $storage 'models\model.gguf'))) {
    if (!(Test-Path -LiteralPath $required)) { throw "Capture prerequisite missing: $required" }
}
$server = $null
$client = $null
$completed = @()
try {
    foreach ($architecture in @('diffusion','autoregressive')) {
        $serverDir = Join-Path $OutputDirectory $architecture
        $null = New-Item -ItemType Directory -Path $serverDir
        if ($architecture -eq 'diffusion' -and $DiffusionEngine -eq 'llama-cpp') {
            $nativeLaunch=Join-Path $serverDir 'native-launch'
            & $env:LEGO_PYTHON (Join-Path $source 'dllm\native_backend.py') --prepare-only --binary $NativeBinary --model $NativeModel `
                --cache-dir (Join-Path $env:HF_HOME 'hub') --output-dir $nativeLaunch --tokens $Tokens --steps $DiffusionSteps --flash-attention $NativeFlashAttention
            if($LASTEXITCODE){throw 'Native server preparation failed.'}
            $executable=$NativeBinary
            $arguments=@('--config',('"'+(Join-Path $nativeLaunch 'native-config.json')+'"'))
        } elseif ($architecture -eq 'diffusion') {
            $executable = $env:LEGO_PYTHON
            $arguments = @('-u',('"'+(Join-Path $source 'dllm\dllm_server.py')+'"'),'--cache-dir',('"'+(Join-Path $env:HF_HOME 'hub')+'"'),'--local-files-only','--steps',$DiffusionSteps,'--tokens',$Tokens,'--port','8087','--backend-variant',$BackendVariant)
        } else {
            $executable = $arServer
            $arguments = @('-m',('"'+(Join-Path $storage 'models\model.gguf')+'"'),'-ngl','99','-c','2048','-np','1','--host','127.0.0.1','--port','8087')
        }
        if (Get-NetTCPConnection -LocalPort 8087 -State Listen -ErrorAction SilentlyContinue) { throw 'Port 8087 is in use; refusing to reuse an unrelated server.' }
        # llama-server /health omits model identity. Bind the owned launch to the
        # actual GGUF bytes before any timed control or game measurement starts.
        $modelWeightHash = if ($architecture -eq 'autoregressive') {
            (Get-FileHash -LiteralPath (Join-Path $storage 'models\model.gguf') -Algorithm SHA256).Hash
        } elseif ($DiffusionEngine -eq 'llama-cpp') {(Get-FileHash -LiteralPath $NativeModel).Hash} else { $null }
        @{architecture=$architecture; executable=$executable; executable_sha256=(Get-FileHash -LiteralPath $executable).Hash;
          model_weight_sha256=$modelWeightHash;
          backend_variant=$(if ($architecture -eq 'diffusion') {$selectedBackend} else {'llama-server-native'});
          arguments=$arguments; interpretation='preliminary unrestricted system comparison, not an architecture-only or scheduled result'} |
            ConvertTo-Json -Depth 8 | Set-Content (Join-Path $serverDir 'server-launch.json') -Encoding UTF8
        $server = Start-Process -FilePath $executable -WindowStyle Hidden -PassThru -ArgumentList $arguments `
            -RedirectStandardOutput (Join-Path $serverDir 'server.stdout.log') -RedirectStandardError (Join-Path $serverDir 'server.stderr.log')
        $null = $server.Handle
        $deadline = [DateTime]::UtcNow.AddSeconds(180)
        $healthy = $false
        while ([DateTime]::UtcNow -lt $deadline -and !$server.HasExited) {
            try { $health = Invoke-RestMethod http://127.0.0.1:8087/health -TimeoutSec 2; $healthy = $health.status -eq 'ok' } catch { $healthy = $false }
            if ($healthy) { break }
            Start-Sleep -Seconds 1
        }
        if (!$healthy) { throw 'Owned model server failed readiness; inspect retained logs.' }
        if ($architecture -eq 'diffusion' -and $DiffusionEngine -eq 'llama-cpp') {
            $placement=[regex]::Matches((Get-Content -LiteralPath (Join-Path $serverDir 'server.stderr.log') -Raw),'offloaded (\d+)/(\d+) layers to GPU')
            if (!$placement.Count -or [int]$placement[$placement.Count-1].Groups[1].Value -lt 1 -or $placement[$placement.Count-1].Groups[1].Value -ne $placement[$placement.Count-1].Groups[2].Value) {throw 'Complete native CUDA layer placement was not confirmed.'}
        }
        $health | ConvertTo-Json -Depth 20 | Set-Content (Join-Path $serverDir 'server-health.json') -Encoding UTF8
        $only = Join-Path $serverDir 'model-only'
        $clientArgs = @(('"'+(Join-Path $source 'dllm\measure_http.py')+'"'),'--server','http://127.0.0.1:8087','--output-dir',('"'+$only+'"'),'--seconds',$Seconds,'--apm',$APM,'--tokens',$Tokens,'--prompt-format',$promptFormat)
        if ($WorkloadFile) {$clientArgs+=@('--workload-file',('"'+$WorkloadFile+'"'))}
        if ($architecture -eq 'diffusion') { $clientArgs += @('--steps',$DiffusionSteps) }
        $client = Start-Process -FilePath $env:LEGO_PYTHON -WindowStyle Hidden -PassThru -ArgumentList $clientArgs `
            -RedirectStandardOutput (Join-Path $serverDir 'model-only.stdout.log') -RedirectStandardError (Join-Path $serverDir 'model-only.stderr.log')
        $null = $client.Handle
        $client.WaitForExit()
        $client.Refresh()
        if ($client.ExitCode -ne 0) { throw 'Model-only measurement failed.' }
        $client.Dispose()
        $client = $null
        $baselineResponse=Get-Content -LiteralPath (Join-Path $only 'summary.json') -Raw | ConvertFrom-Json
        if ($WorkloadFile -and ($baselineResponse.complete_response_comparison_eligible -ne $true -or $baselineResponse.deadline_misses -gt 0 -or $baselineResponse.skipped_arrivals -gt 0)) {
            throw 'Baseline responses are incomplete/invalid or demand is too high; fix quality/budget or lower APM before game capture.'
        }
        for ($repeat=1; $repeat -le $Repetitions; $repeat++) {
            if (Test-Path -LiteralPath (Join-Path $OutputDirectory 'STOP')) { throw 'STOP marker: current completed trials retained.' }
            $trialRoot = Join-Path $serverDir ('concurrent-{0:d2}' -f $repeat)
            $options = @{OutputDirectory=$trialRoot; GameExe=$game; ServerUri='http://127.0.0.1:8087'; Seconds=$Seconds;
                APM=$APM; Tokens=$Tokens; PresentMon=$presentMon; Purpose='complete-response paired unrestricted contention';
                Map=$Map;CaptureController=$CaptureController;SceneWarmup=$SceneWarmup;ScreenPercentage=$ScreenPercentage;
                CameraYawRate=$CameraYawRate;ResX=$ResX;ResY=$ResY;PromptFormat=$promptFormat}
            if ($WorkloadFile) {$options.WorkloadFile=$WorkloadFile}
            if ($architecture -eq 'diffusion') { $options.DiffusionSteps=$DiffusionSteps }
            & (Join-Path $source 'tools\Run-LegoExternalTrial.ps1') @options
            $completed += @{architecture=$architecture; repetition=$repeat; path=$trialRoot}
            @{success=$null; completed=$completed} | ConvertTo-Json -Depth 8 | Set-Content (Join-Path $OutputDirectory 'status.json') -Encoding UTF8
            $trialMeta = Get-Content (Join-Path $trialRoot 'trial\experiment.json') -Raw | ConvertFrom-Json
            & node (Join-Path $source 'tools\Analyze-ConcurrentRun.mjs') (Join-Path $trialRoot 'trial') --fps 60 --llm-baseline $only --gpu-utc-offset $trialMeta.gpu_utc_offset
            if ($LASTEXITCODE) { throw 'Baseline comparison report failed.' }
        }
        Stop-Process -Id $server.Id
        $server.WaitForExit()
        $server.Dispose()
        $server = $null
    }
    & (Join-Path $source 'tools\Run-LegoTrial.ps1') -Mode RenderOnly -GameExe $game -Seconds $Seconds `
        -OutputDirectory (Join-Path $OutputDirectory 'render-only') -PresentMon $presentMon -PresentMonV2 -WprPresent -Purpose 'matched preliminary rendering baseline' `
        -Map $Map -CaptureController $CaptureController -SceneWarmup $SceneWarmup -ScreenPercentage $ScreenPercentage -CameraYawRate $CameraYawRate -ResX $ResX -ResY $ResY
    foreach ($item in $completed) {
        $trialPath = Join-Path $item.path 'trial'
        $trialMeta = Get-Content (Join-Path $trialPath 'experiment.json') -Raw | ConvertFrom-Json
        & node (Join-Path $source 'tools\Analyze-ConcurrentRun.mjs') $trialPath --fps 60 `
            --llm-baseline (Join-Path $OutputDirectory ($item.architecture + '\model-only')) `
            --game-baseline (Join-Path $OutputDirectory 'render-only') --gpu-utc-offset $trialMeta.gpu_utc_offset
        if ($LASTEXITCODE) { throw 'Matched model/render baseline report failed.' }
    }
    @{success=$true; completed=$completed; paper_ready=$false;
      reason='short preliminary workload, sequential model order; inspect focus/capture eligibility and quality before use'} |
        ConvertTo-Json -Depth 8 | Set-Content (Join-Path $OutputDirectory 'status.json') -Encoding UTF8
    & node (Join-Path $source 'tools\Audit-LegoExternalBatch.mjs') $OutputDirectory (Join-Path $OutputDirectory 'eligibility-audit.json')
    if ($LASTEXITCODE) { throw 'Batch eligibility audit failed; retain all captures.' }
} catch {
    @{success=$false; completed=$completed; error=$_.Exception.Message} | ConvertTo-Json -Depth 8 |
        Set-Content (Join-Path $OutputDirectory 'status.json') -Encoding UTF8
    throw
} finally {
    if ($client) { if (!$client.HasExited) { Stop-Process -Id $client.Id }; $client.Dispose() }
    if ($server) { if (!$server.HasExited) { Stop-Process -Id $server.Id }; $server.Dispose() }
}
