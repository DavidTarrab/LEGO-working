[CmdletBinding()]
param([Parameter(Mandatory)][string]$PrimaryBuild,[Parameter(Mandatory)][string]$PrimaryBin,
      [Parameter(Mandatory)][string]$BuildDirectory,[Parameter(Mandatory)][string]$NvtxInclude)
$ErrorActionPreference='Stop'
. (Join-Path $PSScriptRoot 'Enter-LegoEnvironment.ps1')
$build=[IO.Path]::GetFullPath($BuildDirectory)
if(Test-Path -LiteralPath $build){throw 'Preserve earlier diagnostic build; choose a new directory'}
$null=New-Item -ItemType Directory -Path $build
$generated=Join-Path $build 'source'
$python=Join-Path $legoStorage 'toolchains/python312/python.exe'
& $python (Join-Path $PSScriptRoot 'native-dream-measurements/generate.py') --primary (Join-Path $PSScriptRoot 'native-diffusion') --output $generated
if($LASTEXITCODE){throw 'Instrumentation generation failed'}
$vs=$env:LEGO_VS_ROOT
$cmake=Join-Path $vs 'Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'
$ninja=Join-Path $vs 'Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe'
$vcvars=Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
foreach($tool in @($cmake,$ninja,$vcvars)){if(!(Test-Path -LiteralPath $tool)){throw "Build tool missing: $tool"}}
$bin=Join-Path $build 'bin'
$configure='"{0}" -S "{1}" -B "{2}" -G Ninja -DCMAKE_MAKE_PROGRAM="{3}" -DCMAKE_BUILD_TYPE=Release -DLEGO_LLAMA_SOURCE="{4}" -DLEGO_PRIMARY_BUILD="{5}" -DLEGO_GENERATED_SOURCE="{6}" -DLEGO_NVTX_INCLUDE_DIR="{7}" -DLEGO_BINARY_DIR="{8}"' -f $cmake,(Join-Path $PSScriptRoot 'native-dream-measurements'),(Join-Path $build 'compile'),$ninja,(Join-Path $legoStorage 'llama-upstream'),$PrimaryBuild,$generated,$NvtxInclude,$bin
Write-Verbose $configure
$configureBatch=Join-Path $build 'configure.cmd'
@('@echo off',('call "{0}" >nul' -f $vcvars),'if errorlevel 1 exit /b %errorlevel%',$configure,'exit /b %errorlevel%') | Set-Content -LiteralPath $configureBatch -Encoding ASCII
& cmd.exe /d /c $configureBatch
if($LASTEXITCODE){throw 'Diagnostic configuration failed'}
$compileBatch=Join-Path $build 'compile.cmd'
@('@echo off',('call "{0}" >nul' -f $vcvars),'if errorlevel 1 exit /b %errorlevel%',('"{0}" --build "{1}" --parallel 2' -f $cmake,(Join-Path $build 'compile')),'exit /b %errorlevel%') | Set-Content -LiteralPath $compileBatch -Encoding ASCII
& cmd.exe /d /c $compileBatch
if($LASTEXITCODE){throw 'Diagnostic compilation failed'}
Get-ChildItem -LiteralPath $PrimaryBin -Filter '*.dll' | Copy-Item -Destination $bin
$hashes=@{}
Get-ChildItem -LiteralPath $bin | Where-Object {$_.Extension -in @('.exe','.dll')} | ForEach-Object {$hashes[$_.Name]=(Get-FileHash -LiteralPath $_.FullName).Hash.ToLowerInvariant()}
@{purpose='Diagnostic observer only; exact primary DLLs; no primary runtime mutation';files=$hashes;
  source=(Get-Content (Join-Path $generated 'source-manifest.json') -Raw | ConvertFrom-Json);
  cmake_sha256=(Get-FileHash (Join-Path $PSScriptRoot 'native-dream-measurements/CMakeLists.txt')).Hash;
  primary_build=$PrimaryBuild;primary_bin=$PrimaryBin} | ConvertTo-Json -Depth 8 | Set-Content (Join-Path $bin 'measurement-build.json') -Encoding UTF8
