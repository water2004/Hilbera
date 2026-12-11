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
set(HILBERA_RUNTIME_HEADER_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cpp/runtime/runtime.hpp")
set(HILBERA_TRANSACTION_HEADER_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cpp/runtime/transaction.hpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${HILBERA_RUNTIME_HEADER_PATH}" "${HILBERA_TRANSACTION_HEADER_PATH}")
file(READ "${HILBERA_RUNTIME_HEADER_PATH}" HILBERA_RUNTIME_HEADER)
file(READ "${HILBERA_TRANSACTION_HEADER_PATH}" HILBERA_TRANSACTION_HEADER)
string(APPEND HILBERA_RUNTIME_HEADER "\n${HILBERA_TRANSACTION_HEADER}")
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
    # Only Multiprecision headers are used. Symbolic dimensions and exact
    # coefficients must not be limited by Runtime or BLAS integer widths.
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -c "from importlib.metadata import distribution; print(distribution('cmeel-boost').locate_file('cmeel.prefix'))"
        OUTPUT_VARIABLE HILBERA_BOOST_PREFIX OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    set(HILBERA_BOOST_ROOT "" CACHE PATH "Boost header root for source builds")
    find_path(HILBERA_BOOST_INCLUDE_DIR boost/multiprecision/cpp_int.hpp
        HINTS "${HILBERA_BOOST_ROOT}" "${HILBERA_BOOST_ROOT}/include"
              "$ENV{BOOST_ROOT}" "$ENV{BOOST_ROOT}/include"
              "${HILBERA_BOOST_PREFIX}/include")
    if(NOT HILBERA_BOOST_INCLUDE_DIR)
        message(FATAL_ERROR "Boost 1.87+ headers are required. Set HILBERA_BOOST_ROOT or BOOST_ROOT to the directory containing boost/. No Boost libraries need to be built.")
    endif()
    file(STRINGS "${HILBERA_BOOST_INCLUDE_DIR}/boost/version.hpp" HILBERA_BOOST_VERSION_LINE
        REGEX "^#define BOOST_VERSION [0-9]+$")
    string(REGEX REPLACE ".*BOOST_VERSION ([0-9]+).*" "\\1" HILBERA_BOOST_VERSION "${HILBERA_BOOST_VERSION_LINE}")
    if(HILBERA_BOOST_VERSION LESS 108700 OR HILBERA_BOOST_VERSION GREATER_EQUAL 200000)
        message(FATAL_ERROR "Hilbera requires Boost headers >=1.87,<2")
    endif()
    set(BLA_VENDOR OpenBLAS)
    set(BLA_SIZEOF_INTEGER 4)
    set(BLA_PREFER_PKGCONFIG OFF)
    find_package(LAPACK MODULE REQUIRED)
    nanobind_add_module(_core NOMINSIZE ${HILBERA_BINDING_ABI}
        cpp/bindings/bindings.cpp
        cpp/bindings/algebra_spaces.cpp cpp/bindings/algebra_expressions.cpp cpp/bindings/algebra_models.cpp
        cpp/bindings/structure.cpp cpp/bindings/execution.cpp cpp/bindings/foreign.cpp
        cpp/bindings/plans.cpp cpp/bindings/products.cpp cpp/bindings/density.cpp cpp/bindings/maps.cpp
        cpp/bindings/operations.cpp cpp/bindings/spectral.cpp
        cpp/algebra/configurations.cpp cpp/algebra/spaces.cpp
        cpp/algebra/expression.cpp cpp/algebra/placement.cpp cpp/algebra/models.cpp cpp/algebra/time.cpp
        cpp/structure/relations.cpp cpp/structure/sparse.cpp cpp/structure/scalar_proof.cpp cpp/structure/properties.cpp
        cpp/structure/operator_analysis.cpp cpp/structure/lindblad.cpp cpp/structure/map_analysis.cpp cpp/structure/bilateral.cpp cpp/structure/outer_products.cpp
        cpp/execution/coordinates.cpp cpp/execution/context.cpp cpp/execution/model_plan.cpp
        cpp/execution/products.cpp cpp/execution/contractions.cpp cpp/execution/density_coordinates.cpp cpp/execution/density_plan.cpp
        cpp/execution/evolution.cpp cpp/execution/operations.cpp cpp/execution/state_operations.cpp cpp/execution/maps.cpp cpp/execution/spectral.cpp
        cpp/runtime/host_blas.cpp cpp/runtime/host_lu.cpp cpp/runtime/host_schur.cpp cpp/runtime/cpu_schur.cpp cpp/runtime/host_factorization.cpp cpp/runtime/cpu_factorization.cpp cpp/runtime/cpu_runtime.cpp cpp/runtime/cpu_linalg.cpp
        cpp/runtime/cpu_eigenbasis.cpp cpp/runtime/cpu_spectral_inertia.cpp cpp/runtime/cpu_sparse_linalg.cpp cpp/runtime/runtime_ops.cpp
        cpp/operators/operator_action.cpp cpp/operators/density_ops.cpp cpp/operators/measurement.cpp
        cpp/dynamics/scalar_program.cpp cpp/dynamics/lindblad.cpp cpp/dynamics/evolution.cpp
        cpp/dynamics/no_jump.cpp cpp/dynamics/trajectory.cpp
        cpp/propagation/linear_flow.cpp cpp/propagation/linear_solve.cpp cpp/propagation/partial_spectrum.cpp cpp/propagation/harmonic_flow.cpp cpp/propagation/periodic.cpp
        cpp/propagation/chebyshev.cpp cpp/propagation/exponential.cpp cpp/propagation/implicit.cpp
        cpp/propagation/sparse_exponential.cpp cpp/propagation/spectral.cpp)
    target_include_directories(_core PRIVATE cpp "${HILBERA_BOOST_INCLUDE_DIR}")
    target_link_libraries(_core PRIVATE Eigen3::Eigen LAPACK::LAPACK ${CMAKE_DL_LIBS})
    target_compile_definitions(_core PRIVATE
        HILBERA_RUNTIME_ABI="${HILBERA_RUNTIME_ABI}" EIGEN_DONT_PARALLELIZE EIGEN_MPL2_ONLY EIGEN_USE_BLAS)
    install(TARGETS _core LIBRARY DESTINATION hilbera RUNTIME DESTINATION hilbera)
endif()

if(HILBERA_CUDA OR HILBERA_CUDA_WHEEL)
    enable_language(CUDA)
    find_package(CUDAToolkit 12 REQUIRED)
    nanobind_add_module(_cuda NOMINSIZE ${HILBERA_BINDING_ABI}
        cpp/bindings/cuda_bindings.cpp cpp/runtime/cuda_runtime.cu)
    target_include_directories(_cuda PRIVATE cpp)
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
