# === EDIT THIS: Which fly folders to rename ===
# $flyIDs = @("fly390", "fly396")
$flyIDs = @("fly412")

# Base path where fly folders live
$baseRoot = "G:\Other computers\neuralsys\smith\flyVR\matrixStatic\behavioral_data"

# Build list of root folders to process
$rootFolders = @()
foreach ($fly in $flyIDs) {
    $path = Join-Path $baseRoot $fly
    if (Test-Path $path) {
        $rootFolders += $path
    } else {
        Write-Host "?? Fly folder not found, skipping: $path"
    }
}

if (-not $rootFolders) {
    Write-Host "No valid fly folders found. Exiting."
    return
}

foreach ($root in $rootFolders) {

    # Include the fly root + all its subfolders
    $folders = @($root) + (Get-ChildItem -Path $root -Directory -Recurse | Select-Object -ExpandProperty FullName)

    foreach ($folder in $folders) {

        Write-Host "Processing folder: $folder"

        # -------- NON-BG FILES: trialN.csv --------
        $nonBgFiles = Get-ChildItem -Path $folder -Filter "trial*.csv" -File |
            Where-Object { $_.BaseName -match '^trial(\d+)$' }  # no _bg

        $parsedNonBg = @()
        foreach ($f in $nonBgFiles) {
            if ($f.BaseName -match '^trial(\d+)$') {
                $parsedNonBg += [pscustomobject]@{
                    FileObj  = $f
                    OldIndex = [int]$matches[1]
                }
            }
        }

        # Build mapping for non-bg: unique sorted old indices -> 1..N
        $indexMapNonBg = @{}
        $newIndex = 1
        foreach ($old in ($parsedNonBg.OldIndex | Sort-Object -Unique)) {
            $indexMapNonBg[$old] = $newIndex
            $newIndex++
        }

        # -------- BG FILES: trialN_bg.csv --------
        $bgFiles = Get-ChildItem -Path $folder -Filter "trial*_bg.csv" -File

        $parsedBg = @()
        foreach ($f in $bgFiles) {
            if ($f.BaseName -match '^trial(\d+)_bg$') {
                $parsedBg += [pscustomobject]@{
                    FileObj  = $f
                    OldIndex = [int]$matches[1]
                }
            }
        }

        # Build mapping for bg: unique sorted old indices -> 1..M
        $indexMapBg = @{}
        $newIndex = 1
        foreach ($old in ($parsedBg.OldIndex | Sort-Object -Unique)) {
            $indexMapBg[$old] = $newIndex
            $newIndex++
        }

        # If nothing to do, skip
        if (-not $parsedNonBg -and -not $parsedBg) {
            Write-Host "  No trial*.csv files here."
            continue
        }

        # ===== FIRST PASS: rename everything to temp names (avoid collisions) =====
        $tempInfos = @()

        # Non-bg -> temp
        foreach ($item in $parsedNonBg) {
            $f        = $item.FileObj
            $oldIdx   = $item.OldIndex
            $targetIx = $indexMapNonBg[$oldIdx]
            $finalName = "trial$targetIx$($f.Extension)"   # e.g. trial2.csv

            $guid     = [guid]::NewGuid().ToString()
            $tempName = "$($f.BaseName)__tmp_$guid$($f.Extension)"

            Rename-Item -Path $f.FullName -NewName $tempName
            $tempInfos += [pscustomobject]@{
                TempPath  = Join-Path $folder $tempName
                FinalName = $finalName
            }
        }

        # Bg -> temp
        foreach ($item in $parsedBg) {
            $f        = $item.FileObj
            $oldIdx   = $item.OldIndex
            $targetIx = $indexMapBg[$oldIdx]
            $finalName = "trial${targetIx}_bg$($f.Extension)"  # e.g. trial2_bg.csv

            $guid     = [guid]::NewGuid().ToString()
            $tempName = "$($f.BaseName)__tmp_$guid$($f.Extension)"

            Rename-Item -Path $f.FullName -NewName $tempName
            $tempInfos += [pscustomobject]@{
                TempPath  = Join-Path $folder $tempName
                FinalName = $finalName
            }
        }

        # ===== SECOND PASS: temp -> final =====
        foreach ($t in $tempInfos) {
            $finalPath = Join-Path $folder $t.FinalName

            if (Test-Path $finalPath) {
                Write-Host "  ?? Skipping $($t.TempPath) -> $($t.FinalName) (already exists)"
            } else {
                Rename-Item -Path $t.TempPath -NewName $t.FinalName
                Write-Host "  Renamed -> $($t.FinalName)"
            }
        }

        Write-Host "? Done folder: $folder"
    }

    Write-Host "?? Finished fly folder: $root"
}

Write-Host "?? Selected fly folders renumbered."