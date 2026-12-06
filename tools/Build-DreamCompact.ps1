[CmdletBinding()]
param([Parameter(Mandatory)][string]$PrimaryBuild,[Parameter(Mandatory)][string]$PrimaryBin,[Parameter(Mandatory)][string]$BuildDirectory)
$ErrorActionPreference='Stop'
. (Join-Path $PSScriptRoot 'Enter-LegoEnvironment.ps1')
$upstream=Join-Path $legoStorage 'llama-upstream'
$trust='safe.directory='+$upstream.Replace('\','/')
$commit=& git -c $trust -C $upstream rev-parse HEAD
if($LASTEXITCODE -or $commit -ne '0a1ef309cdbb9f2024f58a38fb4c42352c5db569'){throw 'Expected pinned upstream headers'}
$changes=& git -c $trust -C $upstream status --porcelain
if($LASTEXITCODE -or $changes){throw 'Preserve pristine upstream headers'}
if(Get-Process -Name SurvivalGame,lego-diffusion-worker,lego-dream-measurements,lego-dream-optimized,llama-server,nsys,cl,link -ErrorAction SilentlyContinue){throw 'Do not overlap GPU inference or builds'}
$build=[IO.Path]::GetFullPath($BuildDirectory)
if(Test-Path -LiteralPath $build){throw 'Preserve earlier compact build; choose a new directory'}
$null=New-Item -ItemType Directory $build
$generated=Join-Path $build 'source';$bin=Join-Path $build 'bin';$reference=Join-Path $build 'reference-source'
$null=New-Item -ItemType Directory $bin;$null=New-Item -ItemType Directory $reference
$python=Join-Path $legoStorage 'toolchains/python312/python.exe'
& $python (Join-Path $PSScriptRoot 'native-dream-optimized/generate.py') --primary (Join-Path $PSScriptRoot 'native-diffusion') --output $generated
if($LASTEXITCODE){throw 'Compact source generation failed'}
$original=Get-Content (Join-Path $PrimaryBin 'build-info.json') -Raw|ConvertFrom-Json
foreach($entry in $original.source_sha256.PSObject.Properties){
 $file=Join-Path $PSScriptRoot ('native-diffusion/'+$entry.Name)
 if((Get-FileHash $file).Hash.ToLowerInvariant() -ne $entry.Value.ToLowerInvariant()){throw 'Reference native source changed'}
 Copy-Item -LiteralPath $file -Destination (Join-Path $reference $entry.Name)
}
$vs=$env:LEGO_VS_ROOT
$cmake=Join-Path $vs 'Common7/IDE/CommonExtensions/Microsoft/CMake/CMake/bin/cmake.exe'
$ninja=Join-Path $vs 'Common7/IDE/CommonExtensions/Microsoft/CMake/Ninja/ninja.exe'
$vcvars=Join-Path $vs 'VC/Auxiliary/Build/vcvars64.bat'
$env:CUDA_PATH=$env:LEGO_CUDA_ROOT;$env:PATH=(Join-Path $env:LEGO_CUDA_ROOT 'bin')+';'+$env:PATH
$cudaForCmake=$env:LEGO_CUDA_ROOT.Replace('\','/')
$configure='"{0}" -S "{1}" -B "{2}" -G Ninja -DCMAKE_MAKE_PROGRAM="{3}" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 -DCUDAToolkit_ROOT="{4}" -DCMAKE_CUDA_COMPILER="{4}/bin/nvcc.exe" -DLEGO_LLAMA_SOURCE="{5}" -DLEGO_PRIMARY_BUILD="{6}" -DLEGO_GENERATED_SOURCE="{7}" -DLEGO_BINARY_DIR="{8}"' -f $cmake,(Join-Path $PSScriptRoot 'native-dream-optimized'),(Join-Path $build 'compile'),$ninja,$cudaForCmake,(Join-Path $legoStorage 'llama-upstream'),$PrimaryBuild,$generated,$bin
$configureFile=Join-Path $build 'configure.cmd'
@('@echo off',('call "{0}" >nul' -f $vcvars),'if errorlevel 1 exit /b %errorlevel%',($configure+' 2>&1'),'exit /b %errorlevel%')|Set-Content $configureFile -Encoding ASCII
& cmd.exe /d /c $configureFile
if($LASTEXITCODE){throw 'Compact CMake configuration failed'}
$compileFile=Join-Path $build 'compile.cmd'
@('@echo off',('call "{0}" >nul' -f $vcvars),'if errorlevel 1 exit /b %errorlevel%',('"{0}" --build "{1}" --parallel 2 --verbose 2>&1' -f $cmake,(Join-Path $build 'compile')),'exit /b %errorlevel%')|Set-Content $compileFile -Encoding ASCII
& cmd.exe /d /c $compileFile
if($LASTEXITCODE){throw 'Compact compilation failed'}
Get-ChildItem -LiteralPath $PrimaryBin -Filter '*.dll'|Copy-Item -Destination $bin
$dlls=@{};Get-ChildItem $bin -Filter '*.dll'|ForEach-Object {$dlls[$_.Name]=(Get-FileHash $_.FullName).Hash.ToLowerInvariant()}
$inputs=@{};Get-ChildItem (Join-Path $PSScriptRoot 'native-dream-optimized') -File|ForEach-Object {$inputs[$_.Name]=(Get-FileHash $_.FullName).Hash.ToLowerInvariant()}
$original|Add-Member -NotePropertyName source_archive -NotePropertyValue '../reference-source' -Force
$original|Add-Member -NotePropertyName optimization -NotePropertyValue @{source_inputs=$inputs;builder_sha256=(Get-FileHash $PSCommandPath).Hash.ToLowerInvariant();generated_source=(Get-Content (Join-Path $generated 'source-manifest.json') -Raw|ConvertFrom-Json);primary_dll_sha256=$dlls;default_confidence_backend='cpu';independent_dream_pass_budget=$true;forward_policies=@('preserve','skip-no-transfer');qualified=$false;cuda_math='FP64 exp/reduction, fmad=false, ftz=false, prec-div/sqrt=true, no fast-math option'} -Force
$original|ConvertTo-Json -Depth 12|Set-Content (Join-Path $bin 'build-info.json') -Encoding UTF8
@{success=$true;primary_dlls_unchanged=$true;worker_sha256=(Get-FileHash (Join-Path $bin 'lego-dream-optimized.exe')).Hash.ToLowerInvariant();source_inputs=$inputs}|ConvertTo-Json -Depth 6|Set-Content (Join-Path $build 'status.json') -Encoding UTF8
