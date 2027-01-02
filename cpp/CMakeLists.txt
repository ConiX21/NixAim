cmake_minimum_required(VERSION 3.20)
project(VectorAim LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Qt6 REQUIRED COMPONENTS Widgets)
find_package(SDL2 REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc videoio dnn video)

find_path(HIDAPI_INCLUDE_DIR NAMES hidapi/hidapi.h hidapi.h)
find_library(HIDAPI_LIBRARY NAMES hidapi hidapi-hidraw hidapi-libusb)

set(ONNXRUNTIME_DIR "${CMAKE_SOURCE_DIR}/third_party/onnxruntime" CACHE PATH "Dossier ONNX Runtime GPU")
find_path(ORT_INCLUDE_DIR NAMES onnxruntime_cxx_api.h PATHS "${ONNXRUNTIME_DIR}/include" NO_DEFAULT_PATH)
find_library(ORT_LIBRARY NAMES onnxruntime PATHS "${ONNXRUNTIME_DIR}/lib" NO_DEFAULT_PATH)

set(ROOT_DIR "C:/projects/Robot IA Vision" CACHE PATH "Dossier racine du projet")
set(BODY_MODEL "${ROOT_DIR}/yolo26n.onnx" CACHE FILEPATH "Modele ONNX corps")
set(TAG_MODEL  "${ROOT_DIR}/runs/detect/train-2/weights/best.onnx" CACHE FILEPATH "Modele ONNX nametags")

find_package(PkgConfig REQUIRED)
pkg_check_modules(TESSERACT REQUIRED IMPORTED_TARGET tesseract)

add_executable(VectorAim
    src/main.cpp
    src/weapon_ocr.cpp
    src/cod_test_image.hpp
    src/d3d11_renderer.hpp
    src/elgato_mf.hpp
    src/model_crypto.hpp
    src/favorites.hpp
    src/splash.hpp
    src/cursor_hide.hpp
    src/temoins.hpp
    src/melee_detector.hpp
    src/etat_panel.hpp
    src/gps.hpp
    src/gps_panel.hpp
    src/titan_hid.hpp
    src/yolo.hpp
)

qt_add_resources(VectorAim "splash" PREFIX "/" FILES splash.png)

target_compile_definitions(VectorAim PRIVATE
    MODEL_BODY="${BODY_MODEL}"
    MODEL_TAG="${TAG_MODEL}"
)

target_link_libraries(VectorAim PRIVATE
    Qt6::Widgets
    ${OpenCV_LIBS}
    PkgConfig::TESSERACT
    SDL2::SDL2
)

if(WIN32)
    enable_language(RC)
    target_sources(VectorAim PRIVATE VectorAim.rc) # icone de l application
    set_target_properties(VectorAim PROPERTIES WIN32_EXECUTABLE TRUE) # pas de fenetre de console
    target_link_libraries(VectorAim PRIVATE mf mfplat mfreadwrite mfuuid ole32 d3d11 dxgi d3dcompiler winmm hid setupapi bcrypt dwmapi)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_link_options(VectorAim PRIVATE $<$<CONFIG:Release>:-s>)
    endif()

    add_executable(pack_models tools/pack_models.cpp src/model_crypto.hpp)
    target_link_libraries(pack_models PRIVATE bcrypt)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_link_options(pack_models PRIVATE $<$<CONFIG:Release>:-s>)
    endif()
endif()

if(ORT_INCLUDE_DIR AND ORT_LIBRARY)
    target_include_directories(VectorAim PRIVATE ${ORT_INCLUDE_DIR})
    target_link_libraries(VectorAim PRIVATE ${ORT_LIBRARY})
    target_compile_definitions(VectorAim PRIVATE HAVE_ONNXRUNTIME=1)
    # Copie les DLLs ONNX Runtime à côté de VectorAim.exe pour passer avant C:\Windows\System32\onnxruntime.dll
    add_custom_command(TARGET VectorAim POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${ONNXRUNTIME_DIR}/lib/onnxruntime.dll"
            "${ONNXRUNTIME_DIR}/lib/onnxruntime_providers_shared.dll"
            "${ONNXRUNTIME_DIR}/lib/onnxruntime_providers_cuda.dll"
            "${ONNXRUNTIME_DIR}/lib/onnxruntime_providers_tensorrt.dll"
            "$<TARGET_FILE_DIR:VectorAim>"
        COMMENT "Copie des DLLs ONNX Runtime GPU (CUDA + TensorRT) dans build/"
    )
    message(STATUS "YOLO inference backend: ONNX Runtime GPU (${ORT_LIBRARY})")
else()
    message(STATUS "YOLO inference backend: OpenCV DNN (CPU)")
endif()

if(HIDAPI_INCLUDE_DIR AND HIDAPI_LIBRARY)
    target_include_directories(VectorAim PRIVATE ${HIDAPI_INCLUDE_DIR})
    target_link_libraries(VectorAim PRIVATE ${HIDAPI_LIBRARY})
    target_compile_definitions(VectorAim PRIVATE HAVE_HIDAPI=1)
    message(STATUS "Titan Two HID backend: hidapi (${HIDAPI_LIBRARY})")
else()
    target_compile_definitions(VectorAim PRIVATE HAVE_SDL_HIDAPI=1)
    message(STATUS "Titan Two HID backend: SDL2 (SDL_hidapi.h)")
endif()