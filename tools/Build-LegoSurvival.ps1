[CmdletBinding()]
param([string]$ProjectDirectory,[Parameter(Mandatory)][string]$ArchiveDirectory,[ValidateRange(1,16)][int]$Jobs=4)
$ErrorActionPreference='Stop'
. (Join-Path $PSScriptRoot 'Enter-LegoEnvironment.ps1')
if (!$ProjectDirectory) {$ProjectDirectory=Join-Path $legoStorage 'SurvivalBenchmark'}
$project=Join-Path ([IO.Path]::GetFullPath($ProjectDirectory)) 'SurvivalGame.uproject'
$archive=[IO.Path]::GetFullPath($ArchiveDirectory)
if (Test-Path -LiteralPath $archive) {throw 'Choose a new archive; preserve earlier binaries and failures.'}
if (!(Test-Path -LiteralPath (Join-Path $ProjectDirectory 'lego-source.json'))) {throw 'Prepare the reviewed workload first.'}
& (Join-Path $env:LEGO_ENGINE_ROOT 'Engine\Build\BatchFiles\RunUAT.bat') BuildCookRun ('-project='+$project) -noP4 -platform=Win64 -clientconfig=Development -build -cook '-map=/Game/Maps/Landscape_Map' -stage -pak -archive ('-archivedirectory='+$archive) -unattended -utf8output -noxge ("-ubtargs=-MaxParallelActions=$Jobs -2019")
if ($LASTEXITCODE) {throw 'Survival build/cook/package failed; preserve its logs.'}
Write-Host "Packaged workload: $archive\WindowsNoEditor\SurvivalGame\Binaries\Win64\SurvivalGame.exe"
