cmake_minimum_required(VERSION 3.26)
project(Hilbera LANGUAGES CXX)

option(HILBERA_CUDA "Build the optional CUDA runtime" OFF)
option(HILBERA_CUDA_WHEEL "Build only the Windows CUDA companion extension" OFF)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(WIN32 AND NOT MSVC)
    message(FATAL_ERROR "Windows builds must use the MSVC ABI to share the nanobind backend with CPython.")
endif()
if(HILBERA_CUDA_WHEEL AND (NOT WIN32 OR NOT MSVC_CXX_ARCHITECTURE_ID STREQUAL "x64"))
    message(FATAL_ERROR "The CUDA companion wheel is available only for Windows x86-64.")
endif()
find_package(Python 3.11 REQUIRED COMPONENTS Interpreter Development.Module Development.SABIModule)
execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_VARIABLE HILBERA_NANOBIND_DIR OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY
)
find_package(nanobind 3 CONFIG REQUIRED HINTS "${HILBERA_NANOBIND_DIR}")

set(HILBERA_BINDING_ABI BACKEND_MODULE nanobind_backend STABLE_ABI_VERSION 3.11)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/cpp/runtime.hpp")
file(READ cpp/runtime.hpp HILBERA_RUNTIME_HEADER)
string(REPLACE "\r\n" "\n" HILBERA_RUNTIME_HEADER "${HILBERA_RUNTIME_HEADER}")
string(SHA256 HILBERA_RUNTIME_ABI "${HILBERA_RUNTIME_HEADER}")

if(NOT HILBERA_CUDA_WHEEL)
    # cmeel-eigen installs its CMake configuration within this prefix.
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -c "from importlib.metadata import distribution; print(distribution('cmeel-eigen').locate_file('cmeel.prefix'))"
        OUTPUT_VARIABLE HILBERA_EIGEN_PREFIX OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    find_package(Eigen3 3.4 REQUIRED NO_MODULE HINTS "${HILBERA_EIGEN_PREFIX}")
    set(BLA_VENDOR OpenBLAS)
    set(BLA_SIZEOF_INTEGER 4)
    set(BLA_PREFER_PKGCONFIG OFF)
    find_package(LAPACK MODULE REQUIRED)
    nanobind_add_module(_core NOMINSIZE ${HILBERA_BINDING_ABI}
        cpp/bindings.cpp cpp/host_blas.cpp cpp/cpu_runtime.cpp cpp/cpu_linalg.cpp cpp/cpu_eigenbasis.cpp
        cpp/runtime_ops.cpp cpp/operator_action.cpp cpp/density_ops.cpp cpp/measurement.cpp
        cpp/generator.cpp cpp/linear_flow.cpp cpp/exponential.cpp cpp/sparse_exponential.cpp cpp/spectral.cpp)
    target_link_libraries(_core PRIVATE Eigen3::Eigen LAPACK::LAPACK)
    target_compile_definitions(_core PRIVATE
        HILBERA_RUNTIME_ABI="${HILBERA_RUNTIME_ABI}" EIGEN_DONT_PARALLELIZE EIGEN_MPL2_ONLY EIGEN_USE_BLAS)
    install(TARGETS _core LIBRARY DESTINATION hilbera RUNTIME DESTINATION hilbera)
endif()

if(HILBERA_CUDA OR HILBERA_CUDA_WHEEL)
    enable_language(CUDA)
    find_package(CUDAToolkit 12 REQUIRED)
    nanobind_add_module(_cuda NOMINSIZE ${HILBERA_BINDING_ABI} cpp/cuda_bindings.cpp cpp/cuda_runtime.cu)
    set_target_properties(_cuda PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
    target_compile_definitions(_cuda PRIVATE HILBERA_RUNTIME_ABI="${HILBERA_RUNTIME_ABI}")
    if(MSVC)
        target_compile_options(_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor,/utf-8>)
    endif()
    target_link_libraries(_cuda PRIVATE CUDA::cudart CUDA::cublas CUDA::cusolver CUDA::cusparse)
    set(cuda_package hilbera)
    if(HILBERA_CUDA_WHEEL)
        if(NOT CUDAToolkit_VERSION VERSION_EQUAL "13.2.51")
            message(FATAL_ERROR "The CUDA companion wheel requires the pinned CUDA 13.2.51 toolkit.")
        endif()
        # NVCC 13.2 maps Shared to the driver-provided hybrid runtime on Windows.
        set_target_properties(_cuda PROPERTIES CUDA_RUNTIME_LIBRARY Shared
            CUDA_ARCHITECTURES "75-real;80-real;86-real;89-real;90-real;100-real;120-real;120-virtual")
        target_compile_definitions(_cuda PRIVATE HILBERA_CUDA_WHEEL)
        set(cuda_package hilbera_cuda)
        install(FILES packaging/licenses/nanobind.txt DESTINATION hilbera_cuda/licenses)
    endif()
    install(TARGETS _cuda LIBRARY DESTINATION ${cuda_package} RUNTIME DESTINATION ${cuda_package})
endif()
