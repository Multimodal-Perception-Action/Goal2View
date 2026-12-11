$ErrorActionPreference = "Stop"
$hereDir = $PSScriptRoot
$manifest = Get-Content -Raw -LiteralPath (Join-Path $hereDir "internvl-public-manifest.json") | ConvertFrom-Json
if ($manifest.modelId -ne "OpenGVLab/InternVL3-2B" -or $manifest.sha -ne "899155015275a9b7338c7f4677e19c784e0e5a21") { throw "Unexpected public model or revision" }
$localModel = Join-Path $hereDir "public-models/InternVL3-2B"
[IO.Directory]::CreateDirectory($localModel) | Out-Null
$remoteModel = "/amax/lijingxuan/glmap-runtime/native-navigation-cohort-v1/openfrontier/OpenFrontier-main/OpenGVLab/InternVL3-2B"
foreach ($file in ($manifest.siblings | Sort-Object size)) {
    $name = $file.rfilename
    if ($name -notmatch "^[A-Za-z0-9_.-]+\.(json|py|txt|safetensors)$") { continue }
    $dst = Join-Path $localModel $name
    $tmp = "$dst.part"
    if (!(Test-Path -LiteralPath $dst)) {
        $url = "https://huggingface.co/OpenGVLab/InternVL3-2B/resolve/$($manifest.sha)/$name"
        & curl.exe -fsSL --connect-timeout 12 --retry 2 --max-time 1800 -C - $url -o $tmp
        if ($LASTEXITCODE) {throw "Could not download $name ($LASTEXITCODE)"}
        if ((Get-Item -LiteralPath $tmp).Length -ne $file.size) { throw "Wrong size for $name" }
        if ($file.lfs.sha256 -and (Get-FileHash -Algorithm SHA256 -LiteralPath $tmp).Hash.ToLowerInvariant() -ne $file.lfs.sha256) { throw "Content hash mismatch for $name" }
        Move-Item -LiteralPath $tmp -Destination $dst
    }
    & scp -q -o BatchMode=yes -o ConnectTimeout=10 $dst "lijingxuan@10.28.0.106:$remoteModel/$name.part"
    if ($LASTEXITCODE) {throw "Could not copy $name"}
    & ssh -o BatchMode=yes -o ConnectTimeout=10 lijingxuan@10.28.0.106 "mv -n $remoteModel/$name.part $remoteModel/$name"
    if ($LASTEXITCODE) {throw "Could not publish $name"}
    Write-Output "verified $name $($file.size)"
}
