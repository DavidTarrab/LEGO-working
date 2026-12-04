[CmdletBinding()]
param([string]$ProjectDirectory,[Parameter(Mandatory)][string]$ArchiveDirectory,[ValidateRange(1,16)][int]$Jobs=4)
$ErrorActionPreference='Stop'
. (Join-Path $PSScriptRoot 'Enter-LegoEnvironment.ps1')
if (!$ProjectDirectory) {$ProjectDirectory=Join-Path $legoStorage 'SurvivalBenchmark'}
$project=Join-Path ([IO.Path]::GetFullPath($ProjectDirectory)) 'SurvivalGame.uproject'
$archive=[IO.Path]::GetFullPath($ArchiveDirectory)
if (Test-Path -LiteralPath $archive) {throw 'Choose a new archive; preserve earlier binaries and failures.'}
if (!(Test-Path -LiteralPath (Join-Path $ProjectDirectory 'lego-source.json'))) {throw 'Prepare the reviewed workload first.'}
$manifest=Get-Content -LiteralPath (Join-Path $ProjectDirectory 'lego-source.json') -Raw | ConvertFrom-Json
if ($manifest.input_config_sha256 -ne '92490B2166EDAFC687F9AB5357D9D4EF4FD1E5CFB1F4D1BE9B3793F2443B6F40' -or
    (Get-FileHash -LiteralPath (Join-Path $ProjectDirectory 'Config\DefaultInput.ini')).Hash -ne $manifest.input_config_sha256) {
    throw 'Prepare/update the reviewed non-duplicated input mapping before packaging.'
}
if ($manifest.frozen_clock_source_sha256 -ne '6370848F965C96B16B0437164A103C937AA1B33102E0ADB2C7DF98FA66E67362' -or
    (Get-FileHash -LiteralPath (Join-Path $ProjectDirectory 'Source\SurvivalGame\Private\World\SGameState.cpp')).Hash -ne $manifest.frozen_clock_source_sha256) {
    throw 'Prepare/update the reviewed frozen-clock guard before packaging.'
}
$repairPath=Join-Path $ProjectDirectory 'lego-navigation-repair.json'
if (!(Test-Path -LiteralPath $repairPath)) {throw 'Run the backed-up Repair-LegoSurvivalNavigation.py commandlet before packaging; preserve its evidence.'}
$repair=Get-Content -LiteralPath $repairPath -Raw | ConvertFrom-Json
$navAssets=@('Environment/Foliage/HillTree_Tall_02/HillTree_Tall_02','Environment/Foliage/HillTree_01/HillTree_02','Environment/Foliage/HillTreeBush_01/SM_HillTree_Bush_002','Environment/Foliage/HillTreeBush_01/SM_HillTree_Bush_001')
if ($repair.success -ne $true -or $repair.assets.Count -ne $navAssets.Count -or
    $repair.script_sha256 -ne (Get-FileHash -LiteralPath (Join-Path $PSScriptRoot 'Repair-LegoSurvivalNavigation.py')).Hash) {
    throw 'Navigation repair is incomplete or belongs to another repair script.'
}
foreach ($asset in $navAssets) {
    $entry=@($repair.assets | Where-Object {$_.asset -eq ('/Game/'+$asset)})
    if ($entry.Count -ne 1 -or $entry[0].saved -ne $true -or $entry[0].create_on_client_after -ne $true -or
        $entry[0].gather_convex_geometry -ne $false -or
        $entry[0].after_sha256 -ne (Get-FileHash -LiteralPath (Join-Path $ProjectDirectory ('Content/'+$asset+'.uasset'))).Hash) {
        throw ('Reviewed foliage navigation data changed or lacks a successful repair: '+$asset)
    }
}
& (Join-Path $env:LEGO_ENGINE_ROOT 'Engine\Build\BatchFiles\RunUAT.bat') BuildCookRun ('-project='+$project) -noP4 -platform=Win64 -clientconfig=Development -build -cook '-map=/Game/Maps/Landscape_Map' -stage -pak -archive ('-archivedirectory='+$archive) -unattended -utf8output -noxge ("-ubtargs=-MaxParallelActions=$Jobs -2019")
if ($LASTEXITCODE) {throw 'Survival build/cook/package failed; preserve its logs.'}
Write-Host "Packaged workload: $archive\WindowsNoEditor\SurvivalGame\Binaries\Win64\SurvivalGame.exe"
