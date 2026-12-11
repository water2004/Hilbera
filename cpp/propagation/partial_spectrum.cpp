#include "partial_spectrum.hpp"
#include "runtime/orthogonalization.hpp"
#include "runtime/runtime_ops.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>

namespace hb {

PartialEigenpairs partial_hermitian_eigenpairs(Runtime& rt,std::size_t dimension,
    std::size_t count,const EigenAction& action,const EigenAction& search,
    const EigenvalueCount& certify_count,double norm_bound,double rtol,double atol) {
    if(!count||count>=dimension||!std::isfinite(norm_bound)||norm_bound<=0)
        throw std::invalid_argument("partial Hermitian eigenproblem requires 0 < count < dimension and a finite norm bound");
    const auto item=rt.fp32?8u:16u;
    const auto memory_columns=(96u<<20)/item/dimension/4;
    const auto width=std::min({dimension,std::max<std::size_t>(40,6*count+12),memory_columns});
    if(width<=count+1)throw std::length_error("partial eigenproblem exceeds the Krylov workspace budget");
    const auto retain=std::min(width/2,std::max<std::size_t>(count+4,2*count));
    auto basis=rt.empty(dimension,width),images=rt.empty(dimension,width);
    auto work=rt.empty(dimension,1),projection=rt.empty(width,1),correction=rt.empty(width,1);
    Array scaled;
    const auto epsilon=runtime_ops::storage_epsilon(rt);
    const double target=atol+rtol*norm_bound;
    // This local deterministic stream is solely a subspace probe. It never
    // consumes or reseeds the quantum-trajectory Runtime random stream.
    std::mt19937_64 probes(0x10bf0a81d293c7e5ULL);
    std::uniform_real_distribution<double> uniform(-1.,1.);
    const auto seed=[&]() {
        std::vector<Complex> values(dimension);
        for(auto& value:values)value={uniform(probes),uniform(probes)};
        return rt.upload(dimension,1,values.data());
    };
    std::size_t size=0,iterations=0;
    const auto append=[&](Array vector) {
        const auto original=runtime_ops::balanced_norm(rt,vector,scaled);
        if(!original)return false;
        if(size) {
            auto h=projection.view(size,1),c=correction.view(size,1);
            runtime_ops::orthogonalize_twice(rt,vector,basis.view(dimension,size),h,c);
        }
        const auto length=runtime_ops::balanced_norm(rt,vector,scaled);
        // Reject only this numerically dependent candidate direction. This
        // never deletes an eigenstate or certifies an invariant complement.
        if(length<=32*epsilon*original)return false;
        auto column=basis.view(dimension,1,size*dimension);
        rt.linear(column,{vector},{1./length});++size;return true;
    };
    const auto initial=std::min(retain,std::max<std::size_t>(2,count));
    while(size<initial)append(seed());
    bool saw_count_failure=false;
    for(std::size_t cycle=0;cycle<256;++cycle) {
        std::size_t frontier=0;
        while(size<width) {
            search(work,basis.view(dimension,1,(frontier%size)*dimension));++frontier;++iterations;
            if(!append(work)) {
                bool added=false;
                for(unsigned attempt=0;attempt<4&&!added;++attempt)added=append(seed());
                if(!added)break;
            }
        }
        auto q=basis.view(dimension,size),aq=images.view(dimension,size);
        action(aq,q);iterations+=size;
        auto projected=rt.empty(size,size),dual=rt.empty(size,size);
        rt.gemm(projected,q,aq,true,false,1.,0.);
        rt.transform(dual,projected,true,true);
        rt.linear(projected,{projected,dual},{.5,.5});
        auto small=rt.complete_eigenbasis(projected,true);
        const auto values=rt.download(small.values);
        std::vector<std::size_t> order(size);std::iota(order.begin(),order.end(),0);
        std::stable_sort(order.begin(),order.end(),[&](auto a,auto b){return values[a].real()<values[b].real();});
        const auto considered=std::min(size,retain+1);
        auto selected=rt.empty(size,considered);
        for(std::size_t j=0;j<considered;++j) {
            auto column=selected.view(size,1,j*size);
            runtime_ops::copy_to(rt,column,small.vectors.view(size,1,order[j]*size));
        }
        auto vectors=rt.empty(dimension,considered),applied=rt.empty(dimension,considered);
        rt.gemm(vectors,q,selected,false,false,1.,0.);
        // A fresh original action makes the convergence check independent of
        // recursive Ritz residual estimates and an optional inverse action.
        action(applied,vectors);iterations+=considered;
        auto defects=rt.copy(applied);
        std::vector<double> residuals(considered),energies(considered);
        for(std::size_t j=0;j<considered;++j) {
            energies[j]=values[order[j]].real();
            auto defect=defects.view(dimension,1,j*dimension);
            rt.linear(defect,{defect,vectors.view(dimension,1,j*dimension)},{1.,-energies[j]});
            residuals[j]=runtime_ops::balanced_norm(rt,defect,scaled);
        }
        std::size_t converged=0;
        while(converged<considered&&residuals[converged]<=target)++converged;
        bool accepted=false;
        for(std::size_t boundary=count;boundary<=converged&&!accepted;++boundary) {
            if(boundary==size&&size==dimension) {accepted=true;break;}
            if(boundary>=considered)break;
            const auto gap=energies[boundary]-energies[boundary-1];
            const auto uncertainty=8*(residuals[boundary]+residuals[boundary-1])+64*epsilon*norm_bound;
            if(gap<=uncertainty)continue;
            const auto cut=energies[boundary-1]+.5*gap;
            accepted=certify_count(cut,boundary);
            saw_count_failure=saw_count_failure||!accepted;
        }
        if(accepted) {
            auto output=rt.empty(dimension,count);
            runtime_ops::copy_to(rt,output,vectors.view(dimension,count));
            auto gram=rt.empty(count,count);
            rt.gemm(gram,output,output,true,false,1.,0.);
            runtime_ops::shift_diagonal(rt,gram,-1.);
            const auto orthogonality=rt.max_abs(gram);
            if(!std::isfinite(orthogonality)||orthogonality>256*epsilon*std::max(1.,std::log2(double(dimension))))
                throw std::runtime_error("partial eigenvectors failed orthogonality validation");
            energies.resize(count);
            const auto worst=*std::max_element(residuals.begin(),residuals.begin()+count);
            return {std::move(energies),std::move(output),worst/norm_bound,orthogonality,iterations,width};
        }
        // Retain the wanted Ritz subspace, then add independent probes on the
        // next expansion. No unconverged partial result escapes this function.
        auto retained=rt.copy(vectors.view(dimension,std::min(retain,considered)));
        size=0;
        for(std::size_t j=0;j<retained.cols;++j)append(retained.view(dimension,1,j*dimension));
        if(size<width)append(seed());
    }
    throw std::runtime_error(saw_count_failure
        ?"partial eigensolver could not validate the full-domain eigenvalue count; no partial result was returned"
        :"partial Hermitian eigenproblem did not converge within the bounded Krylov work budget; no partial result was returned");
}
} // namespace hb
