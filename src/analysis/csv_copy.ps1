# === EDIT THIS LIST: Add all fly folders you want to process ===
# $flyIDs = @("fly362", "fly363", "fly364", "fly365", "fly366","fly368","fly370","fly374","fly375","fly376","fly377","fly380","fly381", "fly383","fly384")
$flyIDs = @("fly412")
$baseSource = "G:\Other computers\neuralsys\smith\flyVR\matrixStatic\Data"
$baseDestination = "G:\Other computers\neuralsys\smith\flyVR\matrixStatic\behavioral_data"

if (!(Test-Path $baseDestination)) {
    New-Item -ItemType Directory -Path $baseDestination | Out-Null
}

foreach ($fly in $flyIDs) {
    $sourcePath = Join-Path $baseSource $fly

    if (!(Test-Path $sourcePath)) {
        Write-Host "?? Source folder not found: $sourcePath"
        continue
    }

    $flyBaseDest = Join-Path $baseDestination $fly

    foreach ($file in Get-ChildItem -Path $sourcePath -Recurse -Filter "*.csv") {
        # Relative path under the fly folder
        $relative = $file.FullName.Substring($sourcePath.Length).TrimStart('\')
        # Full destination path for this file
        $destFile = Join-Path $flyBaseDest $relative
        $destDir  = Split-Path $destFile -Parent

        if (!(Test-Path $destDir)) {
            New-Item -ItemType Directory -Path $destDir -Force | Out-Null
        }

        Copy-Item $file.FullName $destFile -Force
    }

    Write-Host "? Done copying for $fly"
}