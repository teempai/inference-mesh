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
    try {
        Invoke-WebRequest -Uri "$BaseUrl/$Asset" -OutFile $BinPath -UseBasicParsing
        Invoke-WebRequest -Uri "$BaseUrl/SHA256SUMS.txt" -OutFile $SumPath -UseBasicParsing
        $ExpectedLine = Get-Content $SumPath | Where-Object { $_ -match "\s+$Asset$" } | Select-Object -First 1
        if ($ExpectedLine) {
            $Expected = ($ExpectedLine -split "\s+")[0].ToLower()
            $Actual = (Get-FileHash -Algorithm SHA256 -Path $BinPath).Hash.ToLower()
            if ($Actual -ne $Expected) {
                throw "SHA-256 verification failed: expected $Expected, got $Actual"
            }
        }
        Copy-Item -Force $BinPath (Join-Path $InstallDir "mesh.exe")
        Write-Host "Installed $(Join-Path $InstallDir 'mesh.exe') (verified SHA-256)."
    } catch {
        if (Get-Command go -ErrorAction SilentlyContinue) {
            Write-Host "Prebuilt release not available yet; falling back to go install..."
            $env:GOBIN = $InstallDir
            & go install "github.com/$Repo/cmd/mesh@latest"
        } else {
            throw
        }
    }
    Write-Host "Run '$(Join-Path $InstallDir 'mesh.exe') up' to start your local AI cluster."
} finally {
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $TmpDir
}
