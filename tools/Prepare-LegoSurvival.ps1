[CmdletBinding()]
param([string]$UpstreamDirectory, [string]$ProjectDirectory,[switch]$UpdateController)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'Enter-LegoEnvironment.ps1')
if (!$UpstreamDirectory) {$UpstreamDirectory=Join-Path $legoStorage 'game-samples\EpicSurvivalGame-upstream'}
if (!$ProjectDirectory) {$ProjectDirectory=Join-Path $legoStorage 'SurvivalBenchmark'}
$UpstreamDirectory=[IO.Path]::GetFullPath($UpstreamDirectory)
$ProjectDirectory=[IO.Path]::GetFullPath($ProjectDirectory)
function Protect-FrozenClock([string]$Root) {
    # The upstream HUD divides by TimeScale; zero is the explicit frozen-clock mode.
    $file=Join-Path $Root 'Source\SurvivalGame\Private\World\SGameState.cpp'
    $original='E92C8429A6518C12082FD07235747F0E9F100A14639878ACDEE8A8BB61CF8EEA'
    $patched='6370848F965C96B16B0437164A103C937AA1B33102E0ADB2C7DF98FA66E67362'
    $actual=(Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash
    if ($actual -eq $patched) {return $patched}
    if ($actual -ne $original) {throw 'Survival clock source was independently modified; refusing to overwrite it.'}
    $text=[IO.File]::ReadAllText($file)
    $anchor="int32 ASGameState::GetRealSecondsTillSunrise()`r`n{`r`n"
    $guard="`t// LEGO benchmark: a frozen clock has no finite countdown to sunrise.`r`n`tif (TimeScale <= 0.0f)`r`n`t{`r`n`t`treturn MAX_int32;`r`n`t}`r`n`r`n"
    $updated=$text.Replace($anchor,$anchor+$guard)
    $bytes=[Text.UTF8Encoding]::new($false).GetBytes($updated)
    $sha=[Security.Cryptography.SHA256]::Create()
    try {$expected=[BitConverter]::ToString($sha.ComputeHash($bytes)).Replace('-','')} finally {$sha.Dispose()}
    if ($expected -ne $patched) {throw 'Frozen-clock patch did not produce the reviewed source hash.'}
    [IO.File]::WriteAllBytes($file,$bytes)
    return $patched
}
function Protect-BenchmarkInput([string]$Root) {
    $file=Join-Path $Root 'Config\DefaultInput.ini'
    $original='A801974D599ADCCE5DE24A70476775714D2BFD50D36D18D6CF008834E0B9C48D'
    $patched='92490B2166EDAFC687F9AB5357D9D4EF4FD1E5CFB1F4D1BE9B3793F2443B6F40'
    $actual=(Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash
    if ($actual -eq $patched) {return $patched}
    if ($actual -ne $original) {throw 'Input settings independently modified; refusing to overwrite them.'}
    $text=[IO.File]::ReadAllText($file)
    foreach($axis in @(@('MoveForward','Gamepad_LeftY'),@('MoveRight','Gamepad_LeftX'))) {
        $line='+AxisMappings=(AxisName="'+$axis[0]+'",Scale=-1.000000,Key='+$axis[1]+')'
        $text=$text.Replace($line+"`r`n",'')
    }
    $bytes=[Text.UTF8Encoding]::new($false).GetBytes($text)
    $hash=[Security.Cryptography.SHA256]::Create()
    try {$expected=[BitConverter]::ToString($hash.ComputeHash($bytes)).Replace('-','')} finally {$hash.Dispose()}
    if ($expected -ne $patched) {throw 'Input patch did not produce the reviewed hash.'}
    [IO.File]::WriteAllBytes($file,$bytes)
    return $patched
}
if (Test-Path -LiteralPath $ProjectDirectory) {
    if (!$UpdateController) {throw 'Choose a new project directory; existing work is preserved.'}
    $manifestPath=Join-Path $ProjectDirectory 'lego-source.json'
    $manifest=Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
    foreach ($entry in $manifest.plugin_source_sha256.PSObject.Properties) {
        $installed=Join-Path (Join-Path $ProjectDirectory 'Plugins\LegoBenchmark') $entry.Name
        if ((Get-FileHash -LiteralPath $installed -Algorithm SHA256).Hash -ne $entry.Value) {throw 'Controller was independently modified; refusing to overwrite it.'}
    }
    $clockHash=Protect-FrozenClock $ProjectDirectory
    $inputHash=Protect-BenchmarkInput $ProjectDirectory
    $manifest | Add-Member -NotePropertyName input_config_sha256 -NotePropertyValue $inputHash -Force
    if ($manifest.modifications -notcontains 'Contradictory gamepad axis mappings removed') {$manifest.modifications+=@('Contradictory gamepad axis mappings removed')}
    $manifest | Add-Member -NotePropertyName frozen_clock_source_sha256 -NotePropertyValue $clockHash -Force
    if ($manifest.modifications -notcontains 'Frozen-clock HUD countdown guard') {$manifest.modifications+=@('Frozen-clock HUD countdown guard')}
    Copy-Item -LiteralPath (Join-Path $legoRoot 'scheduler\Plugins\LegoBenchmark') -Destination (Join-Path $ProjectDirectory 'Plugins') -Recurse -Force
    $newHashes=@{}
    Get-ChildItem (Join-Path $legoRoot 'scheduler\Plugins\LegoBenchmark') -Recurse -File | ForEach-Object {
        $newHashes[$_.FullName.Substring((Join-Path $legoRoot 'scheduler\Plugins\LegoBenchmark').Length+1)]=(Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash
    }
    $manifest.plugin_source_sha256=$newHashes
    $manifest | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath $manifestPath -Encoding UTF8
    Write-Host 'Updated only the unchanged managed capture controller.'
    return
}
$trust='safe.directory='+$UpstreamDirectory.Replace('\','/')
$revision=& git -c $trust -C $UpstreamDirectory rev-parse HEAD
if ($LASTEXITCODE -or $revision -ne '3532ed5dd0720d8c9f0f7751b0f5cd4d81e4ecd6') {throw 'Expected the reviewed author UE 4.27 revision.'}
$dirty=& git -c $trust -C $UpstreamDirectory status --porcelain
if ($LASTEXITCODE -or $dirty) {throw 'Preserve an unmodified upstream sample checkout.'}
Copy-Item -LiteralPath (Join-Path $UpstreamDirectory 'SurvivalGame') -Destination $ProjectDirectory -Recurse
$clockHash=Protect-FrozenClock $ProjectDirectory
$inputHash=Protect-BenchmarkInput $ProjectDirectory
$plugins=Join-Path $ProjectDirectory 'Plugins'
$null=New-Item -ItemType Directory -Force -Path $plugins
Copy-Item -LiteralPath (Join-Path $legoRoot 'scheduler\Plugins\LegoBenchmark') -Destination $plugins -Recurse
$projectFile=Join-Path $ProjectDirectory 'SurvivalGame.uproject'
$project=Get-Content -LiteralPath $projectFile -Raw | ConvertFrom-Json
# Offline benchmark: preserve gameplay classes, disable network service login.
foreach ($plugin in $project.Plugins) {if ($plugin.Name -eq 'OnlineSubsystemSteam') {$plugin.Enabled=$false}}
$project.Plugins+=@{Name='LegoBenchmark';Enabled=$true}
$project | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath $projectFile -Encoding UTF8
$config=Join-Path $ProjectDirectory 'Config\DefaultEngine.ini'
$text=[IO.File]::ReadAllText($config).Replace('DefaultPlatformService=Steam','DefaultPlatformService=Null').Replace('bEnabled=true','bEnabled=false')
$text=$text.Replace('GameDefaultMap=/Game/Maps/MainMenu_Entry.MainMenu_Entry','GameDefaultMap=/Game/Maps/Landscape_Map.Landscape_Map')
[IO.File]::WriteAllText($config,$text)
$hashes=@{}
Get-ChildItem (Join-Path $legoRoot 'scheduler\Plugins\LegoBenchmark') -Recurse -File | ForEach-Object {
    $hashes[$_.FullName.Substring((Join-Path $legoRoot 'scheduler\Plugins\LegoBenchmark').Length+1)]=(Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash
}
@{source_repository='https://github.com/tomlooman/EpicSurvivalGame';source_revision=$revision;
  engine='4.27';map='/Game/Maps/Landscape_Map';plugin_source_sha256=$hashes;
  frozen_clock_source_sha256=$clockHash;input_config_sha256=$inputHash;
  modifications=@('Offline Null subsystem','Landscape default map','LEGO capture plugin','Frozen-clock HUD countdown guard','Contradictory gamepad axis mappings removed');
  assets_published=$false} | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath (Join-Path $ProjectDirectory 'lego-source.json') -Encoding UTF8
Write-Host "Prepared survival workload: $ProjectDirectory"
