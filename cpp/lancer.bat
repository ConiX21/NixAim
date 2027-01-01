@echo off
setlocal
rem Lance le programme depuis le dossier cpp\ pour retrouver build\trt_cache et toutes les DLLs (MSYS2, ONNX Runtime GPU, TensorRT 10, CUDA 12 / cuDNN 9)
pushd "%~dp0"
set "ROOT_DIR=%~dp0.."
set "PATH=C:\msys64\ucrt64\bin;%~dp0third_party\onnxruntime\lib;%ROOT_DIR%\venv312\Lib\site-packages\tensorrt_libs;%ROOT_DIR%\venv312\Lib\site-packages\torch\lib;%ROOT_DIR%\venv312\Lib\site-packages\nvidia\cuda_runtime\bin;%PATH%"
set "QT_PLUGIN_PATH=C:\msys64\ucrt64\share\qt6\plugins"
set "QT_QPA_PLATFORM_PLUGIN_PATH=C:\msys64\ucrt64\share\qt6\plugins\platforms"
set "OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS=0"
if not exist "%~dp0build\VectorAim.exe" (
    echo [ERREUR] build\VectorAim.exe introuvable. Compilez d'abord avec construire.sh ou build.ps1.
    popd
    exit /b 1
)
"%~dp0build\VectorAim.exe" %*
set "RC=%ERRORLEVEL%"
popd
exit /b %RC%
