#pragma once

#include <shared_mutex>

namespace hb::host_blas {

// BLAS users share the lock; only an explicit thread setting takes it exclusively.
extern std::shared_mutex thread_limit;

void initialize();
int threads();
void set_threads(int requested);

} // namespace hb::host_blas
