@echo off
rem Lance le programme en trouvant les bibliotheques MSYS2, ONNX Runtime GPU, TensorRT 10 et CUDA 12 / cuDNN 9
set PATH=C:\msys64\ucrt64\bin;%~dp0third_party\onnxruntime\lib;C:\projects\Robot IA Vision\venv312\Lib\site-packages\tensorrt_libs;C:\projects\Robot IA Vision\venv312\Lib\site-packages\torch\lib;C:\projects\Robot IA Vision\venv312\Lib\site-packages\nvidia\cuda_runtime\bin;%PATH%
set QT_PLUGIN_PATH=C:\msys64\ucrt64\share\qt6\plugins
set QT_QPA_PLATFORM_PLUGIN_PATH=C:\msys64\ucrt64\share\qt6\plugins\platforms
set OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS=0
"%~dp0build\elgato.exe" %*