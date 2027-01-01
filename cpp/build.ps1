$env:PATH = "C:\msys64\ucrt64\bin;" + $env:PATH
cmake -S $PSScriptRoot -B (Join-Path $PSScriptRoot "build") -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build (Join-Path $PSScriptRoot "build") -j
if ($LASTEXITCODE -eq 0) {
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "deploy.ps1")
}