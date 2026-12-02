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
& (Join-Path $env:LEGO_ENGINE_ROOT 'Engine\Build\BatchFiles\RunUAT.bat') BuildCookRun ('-project='+$project) -noP4 -platform=Win64 -clientconfig=Development -build -cook '-map=/Game/Maps/Landscape_Map' -stage -pak -archive ('-archivedirectory='+$archive) -unattended -utf8output -noxge ("-ubtargs=-MaxParallelActions=$Jobs -2019")
if ($LASTEXITCODE) {throw 'Survival build/cook/package failed; preserve its logs.'}
Write-Host "Packaged workload: $archive\WindowsNoEditor\SurvivalGame\Binaries\Win64\SurvivalGame.exe"
