[CmdletBinding()]
param([Parameter(Mandatory)][string]$BuildDirectory)
$ErrorActionPreference='Stop'
. (Join-Path $PSScriptRoot 'Enter-LegoEnvironment.ps1')
$build=[IO.Path]::GetFullPath($BuildDirectory)
if(Test-Path $build){throw 'Preserve previous build directory'}
$null=New-Item -ItemType Directory -Path $build
$vs=$env:LEGO_VS_ROOT
$cmake=Join-Path $vs 'Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'
$ninja=Join-Path $vs 'Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe'
$vcvars=Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
$include=(Join-Path $legoRoot 'scheduler/UnrealEngine/Engine/Source/Runtime/SchedulingSystem/TaskDetector/Public').Replace('\','/')
$configure='"{0}" -S "{1}" -B "{2}" -G Ninja -DCMAKE_MAKE_PROGRAM="{3}" -DCMAKE_BUILD_TYPE=Release -DLEGO_SIGNAL_INCLUDE="{4}"' -f $cmake,(Join-Path $PSScriptRoot 'native-signal-measurements'),$build,$ninja,$include
$batch=Join-Path $build 'build.cmd'
@('@echo off',('call "{0}" >nul' -f $vcvars),'if errorlevel 1 exit /b %errorlevel%',$configure,'if errorlevel 1 exit /b %errorlevel%',('"{0}" --build "{1}" --parallel 2' -f $cmake,$build),'exit /b %errorlevel%')|Set-Content $batch -Encoding ASCII
& cmd.exe /d /c $batch
if($LASTEXITCODE){throw 'Signal measurement build failed'}
