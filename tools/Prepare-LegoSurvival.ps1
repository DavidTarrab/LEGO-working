[CmdletBinding()]
param([string]$UpstreamDirectory, [string]$ProjectDirectory,[switch]$UpdateController)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'Enter-LegoEnvironment.ps1')
if (!$UpstreamDirectory) {$UpstreamDirectory=Join-Path $legoStorage 'game-samples\EpicSurvivalGame-upstream'}
if (!$ProjectDirectory) {$ProjectDirectory=Join-Path $legoStorage 'SurvivalBenchmark'}
$UpstreamDirectory=[IO.Path]::GetFullPath($UpstreamDirectory)
$ProjectDirectory=[IO.Path]::GetFullPath($ProjectDirectory)
if (Test-Path -LiteralPath $ProjectDirectory) {
    if (!$UpdateController) {throw 'Choose a new project directory; existing work is preserved.'}
    $manifestPath=Join-Path $ProjectDirectory 'lego-source.json'
    $manifest=Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
    foreach ($entry in $manifest.plugin_source_sha256.PSObject.Properties) {
        $installed=Join-Path (Join-Path $ProjectDirectory 'Plugins\LegoBenchmark') $entry.Name
        if ((Get-FileHash -LiteralPath $installed -Algorithm SHA256).Hash -ne $entry.Value) {throw 'Controller was independently modified; refusing to overwrite it.'}
    }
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
  modifications=@('Offline Null subsystem','Landscape default map','LEGO capture plugin');
  assets_published=$false} | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath (Join-Path $ProjectDirectory 'lego-source.json') -Encoding UTF8
Write-Host "Prepared survival workload: $ProjectDirectory"
