#pragma once

#include "execution/context.hpp"

namespace hb::execution {

struct SpectralCache;
struct SpectralResult {
    std::vector<Complex> values;
    std::vector<algebra::Expr> states;
    std::size_t largest_block=0, numerical_elements=0, product_factors=0, blocks=0;
    double max_local_relative_residual=0, max_local_orthogonality_error=0;
    bool cache_hit=false;
};
SpectralResult eigendecomposition(Context&,const algebra::Expr&,const algebra::Space& space={},
                                  bool hermitian=true);
std::size_t spectral_cache_bytes(const std::shared_ptr<SpectralCache>&);

} // namespace hb::execution
