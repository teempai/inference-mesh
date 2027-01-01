$ErrorActionPreference = "Stop"

$Repo = "teempai/inference-mesh"
$Version = if ($env:MESH_VERSION) { $env:MESH_VERSION } else { "latest" }
$InstallDir = if ($env:MESH_INSTALL_DIR) { $env:MESH_INSTALL_DIR } else { Join-Path $HOME ".local\bin" }
$Asset = "mesh-windows-amd64.exe"

New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
$BaseUrl = if ($Version -eq "latest") {
    "https://github.com/$Repo/releases/latest/download"
} else {
    "https://github.com/$Repo/releases/download/$Version"
}

$TmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("mesh-install-" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $TmpDir | Out-Null

try {
    $BinPath = Join-Path $TmpDir "mesh.exe"
    $SumPath = Join-Path $TmpDir "SHA256SUMS.txt"
    Write-Host "Installing inference-mesh ($Asset) into $InstallDir..."
    $Downloaded = $false
    try {
        Invoke-WebRequest -Uri "$BaseUrl/$Asset" -OutFile $BinPath -UseBasicParsing
        Invoke-WebRequest -Uri "$BaseUrl/SHA256SUMS.txt" -OutFile $SumPath -UseBasicParsing
        $Downloaded = $true
    } catch {
        $Downloaded = $false
    }

    if ($Downloaded) {
        $Matches = @(Get-Content $SumPath | Where-Object { $_ -match "^[0-9a-fA-F]{64}\s+$([regex]::Escape($Asset))$" })
        if ($Matches.Count -ne 1) {
            throw "SHA-256 verification failed: expected exactly 1 checksum entry for $Asset in SHA256SUMS.txt, found $($Matches.Count)"
        }
        $Expected = ($Matches[0] -split "\s+")[0].ToLower()
        $Actual = (Get-FileHash -Algorithm SHA256 -Path $BinPath).Hash.ToLower()
        if ([string]::IsNullOrWhiteSpace($Actual) -or $Actual -ne $Expected) {
            throw "SHA-256 verification failed: expected $Expected, got $Actual"
        }
        Copy-Item -Force $BinPath (Join-Path $InstallDir "mesh.exe")
        Write-Host "Installed $(Join-Path $InstallDir 'mesh.exe') (verified SHA-256)."
    } elseif ($env:MESH_ALLOW_GO_FALLBACK -eq "1" -and (Get-Command go -ErrorAction SilentlyContinue)) {
        Write-Host "Prebuilt release not available; building via go install ($Version)..."
        $env:GOBIN = $InstallDir
        & go install "github.com/$Repo/cmd/mesh@$Version"
        if ($LASTEXITCODE -ne 0) {
            throw "go install failed with exit code $LASTEXITCODE"
        }
        if (-not (Test-Path (Join-Path $InstallDir "mesh.exe"))) {
            throw "go install completed but mesh.exe was not found in $InstallDir"
        }
    } else {
        throw "Could not download verified release binary for $Version ($Asset). Re-run with MESH_ALLOW_GO_FALLBACK=1 to build from source with Go."
    }
    Write-Host "Run '$(Join-Path $InstallDir 'mesh.exe') up' to start your local AI cluster."
} finally {
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $TmpDir
}
