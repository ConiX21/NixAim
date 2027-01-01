# Déploie automatiquement toutes les DLLs MSYS2 / Qt6 / OpenCV / SDL2 nécessaires dans build/
# pour que build\VectorAim.exe soit 100% autonome par simple double-clic (sans lancer.bat).
$ErrorActionPreference = "Stop"

$cppDir   = $PSScriptRoot
$buildDir = Join-Path $cppDir "build"
$exePath  = Join-Path $buildDir "VectorAim.exe"
$msysBin  = "C:\msys64\ucrt64\bin"
$qtPlug   = "C:\msys64\ucrt64\share\qt6\plugins"
$objdump  = Join-Path $msysBin "objdump.exe"

if (-not (Test-Path $exePath)) {
    throw "VectorAim.exe introuvable dans $buildDir. Compilez d'abord avec build.ps1."
}

# 1) Copie des plugins Qt6 essentiels (platforms\qwindows.dll + styles)
$platDst = Join-Path $buildDir "platforms"
New-Item -ItemType Directory -Force -Path $platDst | Out-Null
Copy-Item -Force (Join-Path $qtPlug "platforms\qwindows.dll") $platDst

$styleSrc = Join-Path $qtPlug "styles\qmodernwindowsstyle.dll"
if (Test-Path $styleSrc) {
    $styleDst = Join-Path $buildDir "styles"
    New-Item -ItemType Directory -Force -Path $styleDst | Out-Null
    Copy-Item -Force $styleSrc $styleDst
}

# 2) Résolution récursive des DLLs MSYS2 importées (statique via objdump -p)
$queue = New-Object System.Collections.Generic.Queue[string]
$visited = New-Object 'System.Collections.Generic.HashSet[string]' ([System.StringComparer]::OrdinalIgnoreCase)

$queue.Enqueue($exePath)
$queue.Enqueue((Join-Path $platDst "qwindows.dll"))
if (Test-Path (Join-Path $buildDir "styles\qmodernwindowsstyle.dll")) {
    $queue.Enqueue((Join-Path $buildDir "styles\qmodernwindowsstyle.dll"))
}

$copied = 0
$skipped = 0

while ($queue.Count -gt 0) {
    $cur = $queue.Dequeue()
    if (-not $visited.Add($cur)) { continue }

    $lines = & $objdump -p $cur 2>$null
    foreach ($line in $lines) {
        if ($line -match '^\s*DLL Name:\s*(.+?)\s*$') {
            $dllName = $Matches[1].Trim()
            $srcPath = Join-Path $msysBin $dllName
            if (Test-Path $srcPath) {
                $dstPath = Join-Path $buildDir $dllName
                if (-not (Test-Path $dstPath) -or ((Get-Item $srcPath).LastWriteTimeUtc -gt (Get-Item $dstPath).LastWriteTimeUtc)) {
                    Copy-Item -Force $srcPath $dstPath
                    $copied++
                } else {
                    $skipped++
                }
                if (-not $visited.Contains($srcPath)) {
                    $queue.Enqueue($srcPath)
                }
            }
        }
    }
}

Write-Host "Deploiement termine dans $buildDir : $copied DLLs copiees, $skipped deja a jour."
