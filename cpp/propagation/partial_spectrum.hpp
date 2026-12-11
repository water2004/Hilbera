#pragma once

#include "runtime/runtime.hpp"

#include <functional>

namespace hb {

struct PartialEigenpairs {
    std::vector<double> values;
    Array vectors;
    double relative_residual=0,orthogonality=0;
    std::size_t iterations=0,subspace_dimension=0;
};
using EigenAction=std::function<void(Array&,const Array&)>;
// The count callback establishes how many full-domain eigenvalues lie below
// a tested real cut. It must return false when its evidence is inconclusive.
using EigenvalueCount=std::function<bool(double,std::size_t)>;

// Lowest Hermitian Ritz pairs with thick restarts and complete-domain count
// validation. search may apply an equivalent shift-inverse accelerator;
// Rayleigh-Ritz values and final residuals always use the original action.
PartialEigenpairs partial_hermitian_eigenpairs(Runtime&,std::size_t dimension,
    std::size_t count,const EigenAction& action,const EigenAction& search,
    const EigenvalueCount& certify_count,double norm_bound,double rtol,double atol);

} // namespace hb
