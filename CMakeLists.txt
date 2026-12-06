cmake_minimum_required(VERSION 3.24)
project(Hilbera LANGUAGES CXX)

option(HILBERA_CUDA "Build the optional CUDA runtime" OFF)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(Python 3.11 COMPONENTS Interpreter Development.Module REQUIRED)
find_package(nanobind CONFIG REQUIRED)
# cmeel-eigen installs its CMake configuration within this prefix.
execute_process(
    COMMAND "${Python_EXECUTABLE}" -c "from importlib.metadata import distribution; print(distribution('cmeel-eigen').locate_file('cmeel.prefix'))"
    OUTPUT_VARIABLE HILBERA_EIGEN_PREFIX OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
)
find_package(Eigen3 3.4 REQUIRED NO_MODULE HINTS "${HILBERA_EIGEN_PREFIX}")

nanobind_add_module(_core NOMINSIZE cpp/bindings.cpp cpp/cpu_runtime.cpp cpp/propagation.cpp)
target_link_libraries(_core PRIVATE Eigen3::Eigen)
target_compile_definitions(_core PRIVATE EIGEN_DONT_PARALLELIZE)
install(TARGETS _core LIBRARY DESTINATION hilbera RUNTIME DESTINATION hilbera)

if(HILBERA_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    nanobind_add_module(_cuda NOMINSIZE cpp/cuda_bindings.cpp cpp/cuda_runtime.cu)
    set_target_properties(_cuda PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
    if(MSVC)
        target_compile_options(_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>)
    endif()
    target_link_libraries(_cuda PRIVATE CUDA::cudart CUDA::cublas CUDA::cusolver CUDA::curand CUDA::cusparse)
    install(TARGETS _cuda LIBRARY DESTINATION hilbera RUNTIME DESTINATION hilbera)
endif()
