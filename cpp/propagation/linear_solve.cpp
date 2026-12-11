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
    };
    Size dimension=0,bytes=0,blocks=0;
    double infinity_norm=0;
    SparseArray matrix{};
    std::vector<Step> steps;
    Array triangular(Runtime& rt,const Array& rhs) const {
        auto result=rt.zeros(dimension,rhs.cols);
        for(const auto& step:steps) {
            const auto count=step.rows->positions.size();
            auto indices=rhs.cols==1?rt.prepared_indices(step.rows):rt.indices(batch_indices(step.rows->positions,dimension,rhs.cols));
            auto local=runtime_ops::gather(rt,rhs,indices,count,rhs.cols);
            if(step.coupling.storage)rt.spmm(local,step.coupling,result,-1.,1.);
            auto solved=step.factor?rt.solve(*step.factor,local):runtime_ops::spmm(rt,step.inverse_diagonal,local);
            rt.scatter(result,solved,indices);
        }
        return result;
    }
};

std::shared_ptr<SparseLinearSolve> SparseLinearSolve::prepare(Runtime& rt,Size n,
    const std::vector<Index>& offsets,const std::vector<Index>& columns,const std::vector<Complex>& values,Size budget) {
    if(offsets.size()!=n+1||columns.size()!=values.size()||offsets.back()!=Index(values.size()))
        throw std::invalid_argument("invalid sparse linear-system coordinates");
    auto structure=components(n,offsets,columns);
    const auto item=rt.fp32?8u:16u;
    Size estimate=(n+1)*sizeof(Index)+values.size()*(item+sizeof(Index))+n*sizeof(Index)*4;
    for(const auto& block:structure.rows)if(block.size()>1) {
        if(block.size()>budget/item/block.size())return {};
        const auto cost=block.size()*block.size()*item+16*block.size();
        if(estimate>budget||cost>budget-estimate)return {};
        estimate+=cost;
    }
    // A sparse graph which becomes one dense block has no storage advantage.
    if(structure.rows.size()==1&&n>64)return {};
    if(estimate>budget)return {};
    auto impl=std::make_shared<Impl>();impl->dimension=n;impl->blocks=structure.rows.size();
    impl->bytes=sizeof(Impl)+estimate;
    impl->matrix=rt.sparse(n,n,offsets,columns,values);
    for(Size i=0;i<n;++i){double row=0;for(Index p=offsets[i];p<offsets[i+1];++p)row+=std::abs(values[p]);impl->infinity_norm=std::max(impl->infinity_norm,row);}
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
        for(Size i=0;i<count;++i)local[rows[i]]=Index(i);
        std::vector<Index> coupling_offsets(count+1),coupling_columns,diagonal_offsets(count+1),diagonal_columns;
        std::vector<Complex> coupling_values,diagonal_values,dense;
        if(batch)diagonal_values.resize(count);else dense.assign(count*count,{});
        for(Size i=0;i<count;++i) {
            const auto row=Size(rows[i]);
            for(Index p=offsets[row];p<offsets[row+1];++p) {
                auto col=Size(columns[p]);
                if(structure.owner[row]==structure.owner[col]) {
                    if(batch)diagonal_values[i]=values[p];
                    else dense[i+count*Size(local[col])]=values[p];
                } else {coupling_columns.push_back(Index(col));coupling_values.push_back(values[p]);}
            }
            coupling_offsets[i+1]=Index(coupling_columns.size());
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
        } else step.factor=rt.factor(rt.upload(count,count,dense.data()));
        impl->bytes+=sizeof(Impl::Step)+(coupling_values.size()+diagonal_values.size())*(item+sizeof(Index))+(2*count+2)*sizeof(Index);
        impl->steps.push_back(std::move(step));
        for(auto i:impl->steps.back().rows->positions)local[i]=-1;
    }
    return std::shared_ptr<SparseLinearSolve>(new SparseLinearSolve(std::move(impl)));
}

Array SparseLinearSolve::solve(Runtime& rt,const Array& rhs) const {
    if(rhs.rows!=impl_->dimension)throw std::invalid_argument("linear solve dimension mismatch");
    auto result=impl_->triangular(rt,rhs);
    const auto tolerance=64*runtime_ops::storage_epsilon(rt);
    const auto bnorm=rt.max_abs(rhs);
    for(unsigned iteration=0;iteration<3;++iteration) {
        auto residual=rt.copy(rhs);rt.spmm(residual,impl_->matrix,result,-1.,1.);
        const auto rnorm=rt.max_abs(residual),xnorm=rt.max_abs(result);
        if(!std::isfinite(rnorm)||!std::isfinite(xnorm))throw std::runtime_error("nonfinite structured linear solution");
        // This is a backward error; it is deliberately not called a state
        // error or a probability-tail bound.
        const long double scale=static_cast<long double>(impl_->infinity_norm)*xnorm+bnorm;
        if(rnorm<=tolerance*scale||rnorm==0)return result;
        if(iteration==2)break;
        auto correction=impl_->triangular(rt,residual);rt.linear(result,{result,correction},{1.,1.});
    }
    throw std::runtime_error("structured linear solve failed its full-domain residual check");
}
std::size_t SparseLinearSolve::storage_bytes()const noexcept{return impl_->bytes;}
std::size_t SparseLinearSolve::block_count()const noexcept{return impl_->blocks;}
} // namespace hb
