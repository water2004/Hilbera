#pragma once

#include "runtime/runtime.hpp"

#include <algorithm>
#include <cmath>

namespace hb::runtime_ops {

// Scale only when the ordinary widened dot would underflow or overflow. A
// small returned norm is a numerical quantity, not an exact rank decision.
inline double balanced_norm(Runtime& rt,const Array& x,Array& scaled) {
    const double square=rt.dot(x,x).real();
    const double minimum=rt.fp32?double(std::numeric_limits<float>::min()):std::numeric_limits<double>::min();
    if(std::isfinite(square)&&square>=minimum)return std::sqrt(square);
    const double magnitude=rt.max_abs(x);
    if(!std::isfinite(magnitude))throw std::runtime_error("nonfinite orthogonalization norm");
    if(!magnitude)return 0.;
    if(!scaled.storage||scaled.size()<x.size())scaled=rt.empty(x.rows,x.cols);
    auto work=scaled.view(x.rows,x.cols);
    const double scale=std::max(magnitude,minimum);
    rt.linear(work,{x},{1./scale});
    const double value=scale*std::sqrt(rt.dot(work,work).real());
    if(!std::isfinite(value))throw std::runtime_error("unrepresentable orthogonalization norm");
    return value;
}

// Two classical Gram-Schmidt passes, batched on the selected Runtime. The
// projection output is the sum of both passes; callers retain their own
// Krylov/restart organization and numerical-breakdown policy.
inline void orthogonalize_twice(Runtime& rt,Array& vector,const Array& basis,
    Array& projection,Array& correction) {
    if(!basis.cols)return;
    rt.gemm(projection,basis,vector,true,false,1.,0.);
    rt.gemm(vector,basis,projection,false,false,-1.,1.);
    rt.gemm(correction,basis,vector,true,false,1.,0.);
    rt.gemm(vector,basis,correction,false,false,-1.,1.);
    rt.linear(projection,{projection,correction},{1.,1.});
}
} // namespace hb::runtime_ops
