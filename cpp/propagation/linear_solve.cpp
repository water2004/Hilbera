#include "propagation/linear_solve.hpp"
#include "runtime/runtime_ops.hpp"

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

Array certified_linear_solve(Runtime& rt,const std::function<Array(const Array&)>& action,
    const Array& rhs,Size dimension,double contraction,double rtol,double atol) {
    if(!(contraction>=0&&contraction<1))throw std::invalid_argument("missing complete-domain contraction certificate");
    const auto n=rhs.rows;const auto item=rt.fp32?8u:16u;
    const auto restart=std::min<Size>({48,n,std::max<Size>(4,(96u<<20)/(n*item))});
    const auto epsilon=runtime_ops::storage_epsilon(rt);
    // ||E||_1 <= ||residual||_1/(1-q) <= sqrt(d)||residual||_F/(1-q).
    // This amplification is kept separate from the raw residual test.
    const auto amplification=std::sqrt(double(dimension))/(1-contraction);
    auto result=rt.empty(n,rhs.cols);
    const auto norm=[&](const Array& value){return std::sqrt(std::max(0.,rt.dot(value,value).real()));};
    for(Size column=0;column<rhs.cols;++column) {
        auto original=rhs.view(n,1,column*n);const auto scale=rt.max_abs(original);
        if(!std::isfinite(scale))throw std::runtime_error("nonfinite rhs for certified linear solve");
        auto answer=result.view(n,1,column*n);
        if(scale==0){rt.fill(answer,0.);continue;}
        // Divide in bounded powers of two: 1/scale can overflow (or cast to
        // infinity in FP32) even when the normalized RHS is entirely finite.
        int exponent=0;const auto mantissa=std::frexp(scale,&exponent);
        auto b=rt.copy(original);const auto chunk=rt.fp32?100:900;
        while(exponent>chunk){rt.linear(b,{b},{std::ldexp(1.,-chunk)});exponent-=chunk;}
        while(exponent<-chunk){rt.linear(b,{b},{std::ldexp(1.,chunk)});exponent+=chunk;}
        rt.linear(b,{b},{std::ldexp(1.,-exponent)/mantissa});
        auto x=rt.zeros(n,1);bool converged=false;
        const auto absolute=atol/scale;
        const auto residual_tolerance=absolute+rtol*norm(b);
        for(Size cycle=0;cycle<32;++cycle) {
            auto residual=runtime_ops::combination(rt,{b,action(x)},{1.,-1.});
            auto beta=norm(residual),xnorm=norm(x);
            if(!std::isfinite(beta)||!std::isfinite(xnorm))throw std::runtime_error("nonfinite certified linear iterate");
            if((beta<=residual_tolerance&&amplification*beta<=absolute+rtol*xnorm)||beta==0){converged=true;break;}
            std::vector<Array> basis;basis.reserve(restart+1);
            basis.push_back(runtime_ops::combination(rt,{residual},{1/beta}));
            std::vector<std::vector<Complex>> h(restart+1,std::vector<Complex>(restart));
            std::vector<Complex> s(restart),g(restart+1);std::vector<double> c(restart);g[0]=beta;
            Size count=0;
            for(Size j=0;j<restart;++j) {
                auto v=action(basis[j]);const auto initial=norm(v);
                // Two orthogonalization passes are necessary near a solved
                // invariant subspace, especially for non-normal maps.
                for(unsigned pass=0;pass<2;++pass)for(Size i=0;i<=j;++i) {
                    auto coefficient=rt.dot(basis[i],v);h[i][j]+=coefficient;
                    rt.linear(v,{v,basis[i]},{1.,-coefficient});
                }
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
                if(next<=8*epsilon*initial||next==0||amplification*std::abs(g[j+1])<=absolute+rtol*std::max(xnorm,1.))break;
                basis.push_back(runtime_ops::combination(rt,{v},{1/next}));
            }
            std::vector<Complex> y(count);
            for(Size i=count;i;--i) {
                const auto k=i-1;auto value=g[k];
                for(Size j=k+1;j<count;++j)value-=h[k][j]*y[j];
                if(h[k][k]==Complex{})throw std::runtime_error("certified linear iteration suffered numerical breakdown");
                y[k]=value/h[k][k];
            }
            std::vector<Array> terms{x};std::vector<Complex> weights{1.};
            for(Size j=0;j<count;++j){terms.push_back(basis[j]);weights.push_back(y[j]);}
            rt.linear(x,terms,weights);
        }
        if(!converged) {
            auto residual=runtime_ops::combination(rt,{b,action(x)},{1.,-1.});
            const auto magnitude=norm(residual);
            converged=magnitude<=residual_tolerance&&amplification*magnitude<=absolute+rtol*norm(x);
        }
        if(!converged)throw std::runtime_error("certified linear solve did not meet its residual amplification bound at the selected precision");
        rt.linear(answer,{x},{scale});runtime_ops::check_finite(rt,answer);
    }
    return result;
}
} // namespace hb
