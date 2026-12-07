#pragma once

#include <memory>

#define HB_STRING_IMPL(value) #value
#define HB_STRING(value) HB_STRING_IMPL(value)

namespace hb {

// This capsule transports C++ objects, not Python Stable ABI objects.
inline constexpr char runtime_abi[] = "hilbera.Runtime." HILBERA_RUNTIME_ABI
#if defined(_MSC_VER)
    ".msvc" HB_STRING(_MSC_VER) ".iter" HB_STRING(_ITERATOR_DEBUG_LEVEL)
#if defined(_DLL)
    ".dllcrt"
#else
    ".staticcrt"
#endif
#if defined(_DEBUG)
    ".debug"
#endif
#elif defined(_GLIBCXX_USE_CXX11_ABI)
    ".libstdc++" HB_STRING(_GLIBCXX_USE_CXX11_ABI)
#elif defined(_LIBCPP_ABI_VERSION)
    ".libc++" HB_STRING(_LIBCPP_ABI_VERSION)
#endif
    ;

} // namespace hb

#undef HB_STRING
#undef HB_STRING_IMPL
