[CmdletBinding()]
param([ValidateRange(1,16)][int]$Jobs=4,[string]$BuildDirectory,[string[]]$Targets=@('llama-diffusion-cli','llama-quantize','llama-server','lego-diffusion-worker','lego-diffusion-sampler-test'))
$ErrorActionPreference='Stop'
. (Join-Path $PSScriptRoot 'Enter-LegoEnvironment.ps1')
$upstream=Join-Path $legoStorage 'llama-upstream'
$expected='0a1ef309cdbb9f2024f58a38fb4c42352c5db569'
$trust='safe.directory='+$upstream.Replace('\','/')
$actual=& git -c $trust -C $upstream rev-parse HEAD
if ($LASTEXITCODE -or $actual -ne $expected) {throw 'The reviewed upstream checkout is not present; existing source was not changed.'}
$changes=& git -c $trust -C $upstream status --porcelain
if ($LASTEXITCODE -or $changes) {throw 'Preserve pristine upstream source.'}
$env:GIT_CONFIG_COUNT='1';$env:GIT_CONFIG_KEY_0='safe.directory';$env:GIT_CONFIG_VALUE_0=$upstream.Replace('\','/')
$vs=$env:LEGO_VS_ROOT
$cmake=Join-Path $vs 'Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'
$ninja=Join-Path $vs 'Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe'
$vcvars=Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
if (!$BuildDirectory) {$BuildDirectory=Join-Path $legoStorage 'build\llama-diffusion'}
$build=[IO.Path]::GetFullPath($BuildDirectory)
foreach ($path in @($cmake,$ninja,$vcvars,(Join-Path $env:LEGO_CUDA_ROOT 'bin\nvcc.exe'))) {if (!(Test-Path -LiteralPath $path)) {throw "Build tool missing: $path"}}
foreach ($target in $Targets) {if ($target -notmatch '^[a-z0-9-]+$') {throw 'Invalid target name'}}
$env:CUDA_PATH=$env:LEGO_CUDA_ROOT
$env:PATH=(Join-Path $env:LEGO_CUDA_ROOT 'bin')+';'+$env:PATH
$configure='"{0}" -S "{1}" -B "{2}" -G Ninja -DCMAKE_MAKE_PROGRAM="{3}" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 -DCUDAToolkit_ROOT="{4}" -DCMAKE_CUDA_COMPILER="{4}/bin/nvcc.exe" -DLEGO_LLAMA_SOURCE="{5}"' -f $cmake,(Join-Path $PSScriptRoot 'native-diffusion'),$build,$ninja,$env:LEGO_CUDA_ROOT.Replace('\','/'),$upstream.Replace('\','/')
& cmd.exe /d /c ('""{0}" >nul && {1} 2>&1"' -f $vcvars,$configure)
if ($LASTEXITCODE) {throw 'Diffusion configuration failed'}
& cmd.exe /d /c ('""{0}" >nul && "{1}" --build "{2}" --parallel {3} --target {4} 2>&1"' -f $vcvars,$cmake,$build,$Jobs,($Targets -join ' '))
if ($LASTEXITCODE) {throw 'Diffusion build failed; preserve logs'}
foreach ($pattern in @('cudart64*.dll','cublas64*.dll','cublasLt64*.dll')) {Get-ChildItem (Join-Path $env:LEGO_CUDA_ROOT 'bin') -Filter $pattern | Copy-Item -Destination (Join-Path $build 'bin') -Force}
Copy-Item -LiteralPath (Join-Path $upstream 'LICENSE') -Destination (Join-Path $build 'bin\llama-LICENSE.txt') -Force
$hashes=@{}
foreach($name in @('CMakeLists.txt','LegoDiffusionWorker.cpp','ReferenceSampler.h')) {
    $hashes[$name]=(Get-FileHash -LiteralPath (Join-Path $PSScriptRoot ('native-diffusion\'+$name))).Hash
}
@{upstream_commit=$expected;cuda_graphs_compiled=$true;cuda_architecture='120';build_type='Release';
  targets=$Targets;source_sha256=$hashes} |
    ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $build 'bin\build-info.json') -Encoding UTF8
Write-Host "Native diffusion binaries: $build\bin"
