[CmdletBinding()]
param([string]$ProjectDirectory,[Parameter(Mandatory)][string]$OutputDirectory)
$ErrorActionPreference='Stop'
. (Join-Path $PSScriptRoot 'Enter-LegoEnvironment.ps1')
if (!$ProjectDirectory) {$ProjectDirectory=Join-Path $legoStorage 'SurvivalBenchmark'}
$project=Join-Path ([IO.Path]::GetFullPath($ProjectDirectory)) 'SurvivalGame.uproject'
$output=[IO.Path]::GetFullPath($OutputDirectory)
if (Test-Path -LiteralPath $output) {throw 'Choose a new private evidence directory; preserve earlier attempts.'}
if (Get-Process -Name SurvivalGame,UE4Editor,UE4Editor-Cmd,ShaderCompileWorker,lego-diffusion-worker,llama-server,cl,link -ErrorAction SilentlyContinue) {throw 'Stop model/game/build work before the editor repair.'}
$null=New-Item -ItemType Directory -Path $output
$previousRepairOutput=$env:LEGO_NAV_REPAIR_OUTPUT
$status=@{success=$null;kind='survival-navigation-client-cook-repair'}
$status|ConvertTo-Json|Set-Content -LiteralPath (Join-Path $output 'status.json') -Encoding UTF8
try {
    $env:LEGO_NAV_REPAIR_OUTPUT=Join-Path $output 'repair'
    $options=@(('"'+$project+'"'),'-run=PythonScript','-EnablePlugins=PythonScriptPlugin','-NullRHI','-unattended','-nosound','-NoP4','-UTF8Output',('-Script="'+(Join-Path $PSScriptRoot 'Repair-LegoSurvivalNavigation.py')+'"'))
    $process=Start-Process -FilePath (Join-Path $env:LEGO_ENGINE_ROOT 'Engine/Binaries/Win64/UE4Editor-Cmd.exe') -WindowStyle Hidden -PassThru -ArgumentList $options -RedirectStandardOutput (Join-Path $output 'stdout.log') -RedirectStandardError (Join-Path $output 'stderr.log')
    $null=$process.Handle
    $status.pid=$process.Id
    $status|ConvertTo-Json|Set-Content -LiteralPath (Join-Path $output 'status.json') -Encoding UTF8
    $process.WaitForExit();$process.Refresh();$status.exit_code=$process.ExitCode
    if ($process.ExitCode -ne 0) {throw 'Unreal repair commandlet failed; preserve its logs and backups.'}
    $repair=Get-Content -LiteralPath (Join-Path $env:LEGO_NAV_REPAIR_OUTPUT 'status.json') -Raw|ConvertFrom-Json
    if ($repair.success -ne $true) {throw 'Editor exited zero but the repair script did not succeed.'}
    $status.success=$true
} catch {$status.success=$false;$status.error=$_.Exception.Message;throw}
finally {
    $env:LEGO_NAV_REPAIR_OUTPUT=$previousRepairOutput
    $status|ConvertTo-Json|Set-Content -LiteralPath (Join-Path $output 'status.json') -Encoding UTF8
}
