[CmdletBinding()]
param([Parameter(Mandatory)][ValidateSet('ar','diffusion')][string]$Architecture,
      [Parameter(Mandatory)][string]$OutputDirectory,[int]$Port=8087)
$ErrorActionPreference='Stop'
. (Join-Path $PSScriptRoot 'Enter-LegoDllmEnvironment.ps1')
& $env:LEGO_PYTHON -u (Join-Path $legoRoot 'dllm/primary_pair.py') serve --architecture $Architecture --output-dir $OutputDirectory --port $Port
if ($LASTEXITCODE) {throw 'Primary model server failed; inspect retained output.'}
