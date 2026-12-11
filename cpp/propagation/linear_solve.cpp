#include "propagation/linear_solve.hpp"
#include "runtime/runtime_ops.hpp"
#include "runtime/orthogonalization.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <queue>

namespace hb {
namespace {
using Size = std::size_t;

struct Components {
    std::vector<std::vector<Index>> rows;
    std::vector<Size> owner, level;
};

Components components(Size n,const std::vector<Index>& offsets,const std::vector<Index>& columns) {
    // Iterative Kosaraju avoids a call-stack bound for a long one-way chain.
    std::vector<std::vector<Size>> outgoing(n),incoming(n);
    for(Size i=0;i<n;++i)for(Index p=offsets[i];p<offsets[i+1];++p) {
        auto j=Size(columns[p]);
        if(i!=j){outgoing[j].push_back(i);incoming[i].push_back(j);}
    }
    std::vector<bool> visited(n);std::vector<Size> order;order.reserve(n);
    std::vector<std::pair<Size,Size>> pending;
    for(Size start=0;start<n;++start)if(!visited[start]) {
        visited[start]=true;pending.emplace_back(start,0);
        while(!pending.empty()) {
            auto& [i,next]=pending.back();
            if(next==outgoing[i].size()){order.push_back(i);pending.pop_back();continue;}
            auto j=outgoing[i][next++];
            if(!visited[j]){visited[j]=true;pending.emplace_back(j,0);}
        }
    }
    Components result;result.owner.resize(n);std::fill(visited.begin(),visited.end(),false);
    std::vector<Size> stack;
    for(auto position=order.rbegin();position!=order.rend();++position)if(!visited[*position]) {
        const auto block=result.rows.size();result.rows.emplace_back();stack.push_back(*position);visited[*position]=true;
        while(!stack.empty()) {
            const auto i=stack.back();stack.pop_back();result.owner[i]=block;result.rows.back().push_back(Index(i));
            for(const auto j:incoming[i])if(!visited[j]){visited[j]=true;stack.push_back(j);}
        }
        std::sort(result.rows.back().begin(),result.rows.back().end());
    }
    // Kosaraju's component order follows all directed dependencies.
    result.level.assign(result.rows.size(),0);
    for(Size block=0;block<result.rows.size();++block)for(auto i:result.rows[block])
        for(auto j:outgoing[i])if(result.owner[j]!=block) {
            if(result.owner[j]<block)throw std::logic_error("invalid linear-solve component ordering");
            result.level[result.owner[j]]=std::max(result.level[result.owner[j]],result.level[block]+1);
        }
    return result;
}

bool finite(Complex z){return std::isfinite(z.real())&&std::isfinite(z.imag());}

std::vector<Index> batch_indices(const std::vector<Index>& rows,Size dimension,Size columns) {
    std::vector<Index> result;result.reserve(rows.size()*columns);
    for(Size j=0;j<columns;++j)for(auto i:rows)result.push_back(i+Index(j*dimension));
    return result;
}
} // namespace

struct SparseLinearSolve::Impl {
    struct Step {
        IndexPlanPtr rows;
        SparseArray coupling{},inverse_diagonal{};
        std::optional<Factorization> factor;
        std::optional<SparseFactorization> sparse_factor;
    };
    Size dimension=0,bytes=0,blocks=0;
    SparseArray matrix{};
    std::vector<Index> outgoing_offsets,outgoing_rows;
    std::vector<Step> steps;
    Array triangular(Runtime& rt,const Array& rhs) const {
        auto result=rt.zeros(dimension,rhs.cols);
        for(const auto& step:steps) {
            const auto count=step.rows->positions.size();
            auto indices=rhs.cols==1?rt.prepared_indices(step.rows):rt.indices(batch_indices(step.rows->positions,dimension,rhs.cols));
            auto local=runtime_ops::gather(rt,rhs,indices,count,rhs.cols);
            if(step.coupling.storage)rt.spmm(local,step.coupling,result,-1.,1.);
            auto solved=step.sparse_factor?rt.sparse_solve(*step.sparse_factor,local):
                step.factor?rt.solve(*step.factor,local):runtime_ops::spmm(rt,step.inverse_diagonal,local);
            rt.scatter(result,solved,indices);
        }
        return result;
    }
};

std::shared_ptr<SparseLinearSolve> SparseLinearSolve::prepare(Runtime& rt,Size n,
    const std::vector<Index>& offsets,const std::vector<Index>& columns,const std::vector<Complex>& values,Size budget) {
    if(offsets.size()!=n+1||columns.size()!=values.size()||offsets.front()!=0||
       offsets.back()!=Index(values.size())||!std::is_sorted(offsets.begin(),offsets.end())||
       std::any_of(columns.begin(),columns.end(),[&](Index j){return j<0||Size(j)>=n;}))
        throw std::invalid_argument("invalid sparse linear-system coordinates");
    auto structure=components(n,offsets,columns);
    const auto item=rt.fp32?8u:16u;
    Size estimate=2*(n+1)*sizeof(Index)+values.size()*(item+2*sizeof(Index))+n*sizeof(Index)*4;
    std::vector<Size> entries(structure.rows.size());
    for(Size i=0;i<n;++i)for(Index p=offsets[i];p<offsets[i+1];++p)
        if(structure.owner[i]==structure.owner[columns[p]])++entries[structure.owner[i]];
    std::vector<bool> sparse_blocks(structure.rows.size());
    for(Size k=0;k<structure.rows.size();++k) {
        const auto& block=structure.rows[k];if(block.size()<=1)continue;
        // Small/dense components retain the established dense kernel. Large
        // irreducible sparse components now use a reusable provider factor;
        // graph analysis still includes every coordinate of every block.
        sparse_blocks[k]=rt.supports_sparse_factor()&&block.size()>64&&
            static_cast<long double>(entries[k])*4<static_cast<long double>(block.size())*block.size();
        if(sparse_blocks[k])continue;
        const auto factor_cost=rt.factor_storage_bytes(block.size());
        if(factor_cost>budget||block.size()>(budget-factor_cost)/16)return {};
        const auto cost=factor_cost+16*block.size();
        if(estimate>budget||cost>budget-estimate)return {};
        estimate+=cost;
    }
    // A sparse graph which becomes one dense block has no storage advantage.
    if(structure.rows.size()==1&&n>64&&!sparse_blocks[0])return {};
    if(estimate>budget||sizeof(Impl)>budget-estimate)return {};
    auto impl=std::make_shared<Impl>();impl->dimension=n;impl->blocks=structure.rows.size();
    impl->bytes=sizeof(Impl)+estimate;
    impl->matrix=rt.sparse(n,n,offsets,columns,values);
    impl->outgoing_offsets.assign(n+1,0);impl->outgoing_rows.resize(columns.size());
    for(const auto j:columns)++impl->outgoing_offsets[j+1];
    for(Size i=0;i<n;++i)impl->outgoing_offsets[i+1]+=impl->outgoing_offsets[i];
    auto cursor=impl->outgoing_offsets;
    for(Size i=0;i<n;++i)for(Index p=offsets[i];p<offsets[i+1];++p)impl->outgoing_rows[cursor[columns[p]]++]=Index(i);
    std::map<Size,std::vector<Index>> singletons;
    std::map<Size,std::vector<std::vector<Index>>> levels;
    for(Size block=0;block<structure.rows.size();++block) {
        const auto level=structure.level[block];
        if(structure.rows[block].size()==1)singletons[level].push_back(structure.rows[block][0]);
        else levels[level].push_back(std::move(structure.rows[block]));
    }
    for(auto& [level,rows]:singletons)levels[level].insert(levels[level].begin(),std::move(rows));
    std::vector<Index> local(n,-1);
    for(auto& [level,groups]:levels)for(auto& rows:groups) {
        const auto count=rows.size();
        // The owner relation also identifies a batch of independent
        // singleton components sharing one dependency level.
        const bool batch=rows.empty()||std::all_of(rows.begin(),rows.end(),[&](auto i){
            for(Index p=offsets[i];p<offsets[i+1];++p)if(columns[p]!=i&&structure.owner[columns[p]]==structure.owner[i])return false;
            return true;
        });
        const bool sparse=!batch&&sparse_blocks[structure.owner[rows.front()]];
        for(Size i=0;i<count;++i)local[rows[i]]=Index(i);
        std::vector<Index> coupling_offsets(count+1),coupling_columns,diagonal_offsets(count+1),diagonal_columns;
        std::vector<Complex> coupling_values,diagonal_values,dense;
        if(batch)diagonal_values.resize(count);else if(!sparse)dense.assign(count*count,{});
        for(Size i=0;i<count;++i) {
            const auto row=Size(rows[i]);
            for(Index p=offsets[row];p<offsets[row+1];++p) {
                auto col=Size(columns[p]);
                if(structure.owner[row]==structure.owner[col]) {
                    if(batch)diagonal_values[i]=values[p];
                    else if(sparse){diagonal_columns.push_back(local[col]);diagonal_values.push_back(values[p]);}
                    else dense[i+count*Size(local[col])]=values[p];
                } else {coupling_columns.push_back(Index(col));coupling_values.push_back(values[p]);}
            }
            coupling_offsets[i+1]=Index(coupling_columns.size());
            if(sparse)diagonal_offsets[i+1]=Index(diagonal_columns.size());
        }
        Impl::Step step;step.rows=std::make_shared<IndexPlan>(std::move(rows));
        if(!coupling_values.empty())step.coupling=rt.sparse(count,n,coupling_offsets,coupling_columns,coupling_values);
        if(batch) {
            for(Size i=0;i<count;++i) {
                Complex pivot=diagonal_values[i];
                if(rt.fp32)pivot=std::complex<float>(pivot);
                if(!finite(pivot)||pivot==Complex{})throw std::runtime_error("matrix is numerically singular");
                diagonal_values[i]=Complex(1.)/pivot;
                if(!finite(diagonal_values[i])||(rt.fp32&&!finite(Complex(std::complex<float>(diagonal_values[i])))))
                    throw std::runtime_error("diagonal inverse exceeds selected precision");
                diagonal_offsets[i+1]=Index(i+1);diagonal_columns.push_back(Index(i));
            }
            step.inverse_diagonal=rt.sparse(count,count,diagonal_offsets,diagonal_columns,diagonal_values);
        } else if(sparse) {
            if(impl->bytes>=budget)return {};
            auto prepared=rt.sparse_factor(count,diagonal_offsets,diagonal_columns,diagonal_values,budget-impl->bytes);
            if(!prepared.storage)return {};
            impl->bytes+=prepared.bytes;step.sparse_factor=std::move(prepared);
        } else {
            auto prepared=rt.factor(rt.upload(count,count,dense.data()));
            // Admission and retained cache accounting use the same provider
            // contract. CPU LU retains the original matrix for refinement;
            // charging only one dense matrix would undercount it by half.
            const auto planned=rt.factor_storage_bytes(count);
            const auto actual=prepared.bytes?prepared.bytes:planned;
            if(actual>planned) {
                if(impl->bytes>budget||actual-planned>budget-impl->bytes)return {};
                impl->bytes+=actual-planned;
            } else impl->bytes-=planned-actual;
            step.factor=std::move(prepared);
        }
        impl->bytes+=sizeof(Impl::Step)+(coupling_values.size()+diagonal_values.size())*(item+sizeof(Index))+(2*count+2)*sizeof(Index);
        if(impl->bytes>budget)return {};
        impl->steps.push_back(std::move(step));
        for(auto i:impl->steps.back().rows->positions)local[i]=-1;
    }
    return std::shared_ptr<SparseLinearSolve>(new SparseLinearSolve(std::move(impl)));
}

Array SparseLinearSolve::solve(Runtime& rt,const Array& rhs,double rtol,double atol) const {
    if(rhs.rows!=impl_->dimension)throw std::invalid_argument("linear solve dimension mismatch");
    auto result=impl_->triangular(rt,rhs);
    std::vector<double> bnorm(rhs.cols);
    for(Size j=0;j<rhs.cols;++j)bnorm[j]=rt.max_abs(rhs.view(rhs.rows,1,j*rhs.rows));
    for(unsigned iteration=0;iteration<3;++iteration) {
        auto residual=rt.copy(rhs);rt.spmm(residual,impl_->matrix,result,-1.,1.);
        bool accepted=true;
        if(!std::isfinite(rt.max_abs(result)))throw std::runtime_error("nonfinite structured linear solution");
        // This is a complete-equation residual, not a state error or a
        // probability-tail bound. Conditioning remains a separate issue.
        for(Size j=0;j<rhs.cols;++j) {
            const auto rnorm=rt.max_abs(residual.view(rhs.rows,1,j*rhs.rows));
            if(!std::isfinite(rnorm)||!std::isfinite(bnorm[j]))throw std::runtime_error("nonfinite structured linear solution");
            const long double tolerance=static_cast<long double>(rtol)*bnorm[j]+atol;
            accepted=accepted&&(rnorm<=tolerance||rnorm==0);
        }
        if(accepted)return result;
        if(iteration==2)break;
        auto correction=impl_->triangular(rt,residual);rt.linear(result,{result,correction},{1.,1.});
    }
    throw std::runtime_error("structured linear solve failed its full-domain residual check");
}
std::size_t SparseLinearSolve::storage_bytes()const noexcept{return impl_->bytes;}
std::size_t SparseLinearSolve::block_count()const noexcept{return impl_->blocks;}
std::vector<Index> SparseLinearSolve::solution_support(const std::vector<Index>& initial)const {
    // This reduction is valid only after preparation has checked every
    // diagonal block, including blocks absent from the right-hand side.
    // An invariant subspace of a finite invertible L is invariant under L^-1.
    std::vector<bool> seen(impl_->dimension);std::vector<Index> pending;
    for(const auto i:initial) {
        if(i<0||Size(i)>=impl_->dimension)throw std::invalid_argument("rhs support exceeds linear-system domain");
        if(!seen[i]){seen[i]=true;pending.push_back(i);}
    }
    for(Size next=0;next<pending.size();++next) {
        const auto i=pending[next];
        for(Index p=impl_->outgoing_offsets[i];p<impl_->outgoing_offsets[i+1];++p) {
            const auto j=impl_->outgoing_rows[p];if(!seen[j]){seen[j]=true;pending.push_back(j);}
        }
    }
    std::sort(pending.begin(),pending.end());return pending;
}

Array flexible_linear_solve(Runtime& rt,const LinearSolveAction& action,
    const LinearSolveAction& precondition,const Array& rhs,double inverse_bound,
    double rtol,double atol,IterativeSolveStats* statistics,const Array* initial) {
    if(!action||!std::isfinite(inverse_bound)||inverse_bound<=0)
        throw std::invalid_argument("iterative solve requires a finite positive complete-domain inverse bound");
    if(!std::isfinite(rtol)||!std::isfinite(atol)||rtol<0||atol<0||(!rtol&&!atol))
        throw std::invalid_argument("iterative solve requires a positive error budget");
    if(initial&&(initial->rows!=rhs.rows||initial->cols!=rhs.cols))
        throw std::invalid_argument("iterative initial value shape mismatch");
    IterativeSolveStats local;
    auto& stats=statistics?*statistics:local;
    const auto n=rhs.rows;const auto item=rt.fp32?8u:16u;
    if(!n)return rt.empty(rhs.rows,rhs.cols);
    constexpr Size budget=96u<<20;
    const auto columns=budget/item/n;
    const auto factor=precondition?2u:1u;
    if(columns<=10+factor)throw std::length_error("iterative solve exceeds its resident workspace budget");
    const auto restart=std::min<Size>({48,n,(columns-10)/factor});
    const auto epsilon=runtime_ops::storage_epsilon(rt);
    auto result=rt.empty(n,rhs.cols);
    auto basis=rt.empty(n,restart+1);
    auto images=precondition?rt.empty(n,restart):Array{};
    auto projection=rt.empty(restart,1),correction=rt.empty(restart,1);
    Array scaled;
    stats.workspace_bytes=std::max(stats.workspace_bytes,
        (n*(factor*restart+10)+2*restart)*item);
    const auto norm=[&](const Array& value){return runtime_ops::balanced_norm(rt,value,scaled);};
    const auto apply=[&](const Array& value){++stats.action_calls;return action(value);};
    const auto divide=[&](const Array& value,double divisor) {
        int exponent=0;const auto mantissa=std::frexp(divisor,&exponent);
        auto out=rt.copy(value);const auto chunk=rt.fp32?100:900;
        while(exponent>chunk){rt.linear(out,{out},{std::ldexp(1.,-chunk)});exponent-=chunk;}
        while(exponent<-chunk){rt.linear(out,{out},{std::ldexp(1.,chunk)});exponent+=chunk;}
        rt.linear(out,{out},{std::ldexp(1.,-exponent)/mantissa});return out;
    };
    for(Size column=0;column<rhs.cols;++column) {
        const auto original=rhs.view(n,1,column*n);const auto scale=rt.max_abs(original);
        if(!std::isfinite(scale))throw std::runtime_error("nonfinite rhs for iterative linear solve");
        auto answer=result.view(n,1,column*n);
        if(scale==0){rt.fill(answer,0.);continue;}
        // The solution's physical/probability weight is restored only once.
        // Bounded binary rescaling also handles subnormal RHS values.
        auto b=divide(original,scale);
        auto x=initial?divide(initial->view(n,1,column*n),scale):rt.zeros(n,1);
        const long double absolute=static_cast<long double>(atol)/scale;
        const auto bnorm=norm(b);
        const long double residual_tolerance=absolute+static_cast<long double>(rtol)*bnorm;
        auto residual=initial?runtime_ops::combination(rt,{b,apply(x)},{1.,-1.}):rt.copy(b);
        bool converged=false;
        for(Size cycle=0;cycle<=32;++cycle) {
            const auto beta=norm(residual),xnorm=norm(x);
            if(!std::isfinite(beta)||!std::isfinite(xnorm))throw std::runtime_error("nonfinite iterative linear solution");
            if((beta<=residual_tolerance&&static_cast<long double>(inverse_bound)*beta<=absolute+static_cast<long double>(rtol)*xnorm)||beta==0) {
                stats.residual_norm=std::max(stats.residual_norm,beta*scale);
                stats.amplified_residual=std::max(stats.amplified_residual,beta*scale*inverse_bound);
                converged=true;break;
            }
            if(cycle==32)break;
            if(cycle)++stats.restarts;
            auto first=basis.view(n,1);rt.linear(first,{residual},{1/beta});
            std::vector<std::vector<Complex>> h(restart+1,std::vector<Complex>(restart));
            std::vector<Complex> s(restart),g(restart+1);std::vector<double> c(restart);g[0]=beta;
            Size count=0;
            for(Size j=0;j<restart;++j) {
                ++stats.iterations;
                auto z=basis.view(n,1,j*n);
                if(precondition) {
                    ++stats.preconditioner_calls;
                    auto prepared=precondition(z);
                    if(prepared.rows!=n||prepared.cols!=1)throw std::invalid_argument("preconditioner changed the complete vector domain");
                    z=images.view(n,1,j*n);runtime_ops::copy_to(rt,z,prepared);
                }
                auto v=apply(z);if(v.storage==z.storage)v=rt.copy(v);const auto original_norm=norm(v);
                auto hcol=projection.view(j+1,1),corr=correction.view(j+1,1);
                runtime_ops::orthogonalize_twice(rt,v,basis.view(n,j+1),hcol,corr);
                const auto coefficients=rt.download(hcol);
                for(Size i=0;i<=j;++i)h[i][j]=coefficients[i];
                const auto next=norm(v);h[j+1][j]=next;
                for(Size i=0;i<j;++i) {
                    auto upper=c[i]*h[i][j]+s[i]*h[i+1][j];
                    h[i+1][j]=-std::conj(s[i])*h[i][j]+c[i]*h[i+1][j];h[i][j]=upper;
                }
                const auto a=h[j][j],bnext=h[j+1][j];const auto aa=std::abs(a),bb=std::abs(bnext);
                if(bb==0){c[j]=1.;s[j]=0.;}
                else if(aa==0){c[j]=0.;s[j]=std::conj(bnext)/bb;}
                else {const auto length=std::hypot(aa,bb);c[j]=aa/length;s[j]=(a/aa)*std::conj(bnext)/length;}
                h[j][j]=c[j]*a+s[j]*bnext;h[j+1][j]=0.;
                auto upper=c[j]*g[j]+s[j]*g[j+1];g[j+1]=-std::conj(s[j])*g[j]+c[j]*g[j+1];g[j]=upper;
                count=j+1;
                // A Hessenberg estimate only ends this cycle. Acceptance
                // below always recomputes the original equation residual.
                if(next<=8*epsilon*original_norm||next==0||
                   static_cast<long double>(inverse_bound)*std::abs(g[j+1])<=absolute+rtol*std::max(xnorm,1.))break;
                auto next_basis=basis.view(n,1,(j+1)*n);rt.linear(next_basis,{v},{1/next});
            }
            std::vector<Complex> y(count);
            for(Size i=count;i;--i) {
                const auto k=i-1;auto value=g[k];
                for(Size j=k+1;j<count;++j)value-=h[k][j]*y[j];
                if(h[k][k]==Complex{})throw std::runtime_error("iterative linear solve suffered numerical breakdown");
                y[k]=value/h[k][k];
            }
            auto weights=rt.upload(count,1,y.data());
            rt.gemm(x,(precondition?images:basis).view(n,count),weights,false,false,1.,1.);
            residual=runtime_ops::combination(rt,{b,apply(x)},{1.,-1.});
        }
        if(!converged)throw std::runtime_error("certified linear solve did not meet its original residual amplification bound at the selected precision");
        rt.linear(answer,{x},{scale});runtime_ops::check_finite(rt,answer);
        if(scale!=1.) {
            // Restoring a physical/probability weight can underflow only
            // some solution components. A finite result (or a nonzero
            // largest component) cannot establish that those losses are
            // harmless after the original operator amplifies them.
            auto restored=runtime_ops::combination(rt,{original,apply(answer)},{1.,-1.});
            const auto error=norm(restored),bnorm_original=norm(original),xnorm=norm(answer);
            if(!std::isfinite(error)||error>static_cast<long double>(atol)+static_cast<long double>(rtol)*bnorm_original||
               static_cast<long double>(inverse_bound)*error>static_cast<long double>(atol)+static_cast<long double>(rtol)*xnorm)
                throw std::runtime_error("certified linear solve cannot preserve the original residual tolerance after restoring its weight in the selected precision");
            stats.residual_norm=std::max(stats.residual_norm,error);
            stats.amplified_residual=std::max(stats.amplified_residual,error*inverse_bound);
        }
    }
    return result;
}

Array certified_linear_solve(Runtime& rt,const std::function<Array(const Array&)>& action,
    const Array& rhs,Size dimension,double contraction,double rtol,double atol) {
    if(!(contraction>=0&&contraction<1))throw std::invalid_argument("missing complete-domain contraction certificate");
    // ||E||_1 <= ||residual||_1/(1-q) <= sqrt(d)||residual||_F/(1-q).
    // This amplification is kept separate from the raw residual test.
    const auto amplification=std::sqrt(double(dimension))/(1-contraction);
    return flexible_linear_solve(rt,action,{},rhs,amplification,rtol,atol);
}
} // namespace hb
