#include "execution/spectral.hpp"
#include "execution/products.hpp"
#include "execution/operations.hpp"
#include "algebra/placement.hpp"
#include "structure/lindblad.hpp"
#include "runtime/runtime_ops.hpp"
#include "runtime/orthogonalization.hpp"
#include "propagation/partial_spectrum.hpp"

#include <algorithm>
#include <cmath>
#include <list>
#include <numeric>
#include <set>
#include <queue>

namespace hb::execution {
using algebra::Expr;
using algebra::Space;
namespace {
struct NonHermitian : std::invalid_argument { using std::invalid_argument::invalid_argument; };
struct Spectrum {
    Space space;
    std::vector<Complex> values;
    std::vector<Resident> vectors;
    std::vector<std::shared_ptr<const Spectrum>> factors;
    // Indices of the local eigenstates. No numerical joint columns are stored.
    std::vector<std::vector<std::size_t>> combinations;
    std::size_t largest_block=0,numerical_elements=0,product_factors=0,blocks=0,bytes=0;
    double residual=0,orthogonality=0,absolute_residual=0;
    std::size_t krylov_iterations=0,max_krylov_dimension=0;
};
using SpectrumPtr=std::shared_ptr<const Spectrum>;
constexpr std::size_t cache_budget=16u<<20;
// A complete dense spectrum necessarily needs quadratic storage. Reject an
// unsupported opaque problem before allocating several enormous work arrays.
constexpr std::size_t dense_matrix_budget=256u<<20;

bool finite(Complex value) { return std::isfinite(value.real()) && std::isfinite(value.imag()); }
double tolerance(const Runtime& runtime,std::size_t dimension) {
    return 64*std::numeric_limits<double>::epsilon()*std::max(1.,std::log2(double(dimension)+1))
        *(runtime.fp32?std::ldexp(1.,29):1.);
}
void require_dense_capacity(Runtime& runtime,std::size_t dimension) {
    const auto bytes=runtime.fp32?8u:16u;
    if(dimension && dimension>dense_matrix_budget/bytes/dimension)
        throw std::length_error("complete eigendecomposition exceeds the dense workspace budget; no exact smaller factors or blocks were proved");
}
void sort_spectrum(Spectrum& result,bool hermitian) {
    std::vector<std::size_t> order(result.values.size());
    std::iota(order.begin(),order.end(),0);
    std::stable_sort(order.begin(),order.end(),[&](auto a,auto b) {
        const auto x=result.values[a],y=result.values[b];
        if(x.real()!=y.real())return x.real()<y.real();
        return !hermitian && x.imag()<y.imag();
    });
    std::vector<Complex> values;values.reserve(order.size());
    std::vector<Resident> vectors;vectors.reserve(result.vectors.size());
    std::vector<std::vector<std::size_t>> combinations;combinations.reserve(result.combinations.size());
    for(auto index:order) {
        values.push_back(result.values[index]);
        if(!result.vectors.empty())vectors.push_back(result.vectors[index]);
        if(!result.combinations.empty())combinations.push_back(std::move(result.combinations[index]));
    }
    result.values=std::move(values);result.vectors=std::move(vectors);
    result.combinations=std::move(combinations);
}
void record_storage(Spectrum& result,Runtime& runtime) {
    result.bytes=sizeof(Spectrum)+result.values.capacity()*sizeof(Complex)
        +result.vectors.capacity()*sizeof(Resident)+result.factors.capacity()*sizeof(SpectrumPtr)
        +result.combinations.capacity()*sizeof(std::vector<std::size_t>);
    for(const auto& choices:result.combinations)result.bytes+=choices.capacity()*sizeof(std::size_t);
    for(const auto& factor:result.factors)result.bytes+=factor->bytes;
    if(result.factors.empty()) {
        result.bytes+=result.numerical_elements*(runtime.fp32?8:16);
        std::set<const Coordinates*> coordinates;
        for(const auto& vector:result.vectors)
            if(vector.coordinates && coordinates.insert(vector.coordinates.get()).second)
                result.bytes+=vector.coordinates->storage_bytes();
    }
}

void decompose_block(Context& context,Spectrum& result,const Array& matrix,
                     const std::vector<Index>& positions,bool hermitian) {
    auto& rt=*context.runtime;
    const auto n=matrix.rows,dimension=result.space.numeric_dim();
    const auto scale=rt.one_norm(matrix),tol=tolerance(rt,n);
    if(!std::isfinite(scale))throw std::invalid_argument("eigendecomposition requires finite coefficients");
    Array input=matrix;
    if(hermitian) {
        auto dual=rt.empty(n,n),defect=rt.empty(n,n);
        rt.transform(dual,matrix,true,true);
        rt.linear(defect,{matrix,dual},{1.,-1.});
        if(rt.one_norm(defect)>tol*std::max(scale,std::numeric_limits<double>::min()))
            throw NonHermitian("eigh requires a Hermitian operator within the selected precision");
        // Numerical validation is not an exact Hermiticity certificate. Make
        // the accepted rounding convention explicit and check residuals below
        // against the original matrix, including its small antisymmetric part.
        rt.linear(dual,{matrix,dual},{.5,.5});input=std::move(dual);
    }
    auto basis=rt.complete_eigenbasis(input,hermitian);
    if(!basis.values.storage || !basis.vectors.storage)
        throw std::runtime_error("Runtime did not return a complete eigendecomposition");
    auto values=rt.download(basis.values);
    if(values.size()!=n || !std::all_of(values.begin(),values.end(),finite) ||
       !std::isfinite(rt.max_abs(basis.vectors)))
        throw std::runtime_error("eigendecomposition produced nonfinite eigenpairs");
    // Both LAPACK and cuSOLVER produce unit columns. Check and normalize their
    // numerical columns without constructing any proof of exact orthogonality.
    for(std::size_t column=0;column<n;++column) {
        auto vector=basis.vectors.view(n,1,column*n);
        const auto weight=rt.dot(vector,vector).real();
        if(!std::isfinite(weight) || weight<=0)throw std::runtime_error("eigensolver returned a zero eigenvector");
        rt.linear(vector,{vector},{1/std::sqrt(weight)});
    }
    auto defect=rt.empty(n,n);
    rt.gemm(defect,matrix,basis.vectors,false,false,1.,0.);
    double max_value=0;
    for(std::size_t column=0;column<n;++column) {
        auto target=defect.view(n,1,column*n);
        rt.linear(target,{target,basis.vectors.view(n,1,column*n)},{1.,-values[column]});
        max_value=std::max(max_value,std::abs(values[column]));
    }
    const auto denominator=(scale+max_value)*rt.one_norm(basis.vectors);
    const auto residual=rt.one_norm(defect)/std::max(denominator,std::numeric_limits<double>::min());
    if(!std::isfinite(residual) || residual>8*tol)
        throw std::runtime_error("eigendecomposition failed its backward-residual check");
    result.residual=std::max(result.residual,residual);
    if(hermitian) {
        rt.gemm(defect,basis.vectors,basis.vectors,true,false,1.,0.);
        runtime_ops::shift_diagonal(rt,defect,-1.);
        const auto error=rt.max_abs(defect);
        if(!std::isfinite(error) || error>8*tol)
            throw std::runtime_error("Hermitian eigenvectors failed their orthogonality check");
        result.orthogonality=std::max(result.orthogonality,error);
    }
    auto coordinates=positions.size()==dimension?CoordinatePtr{}:coordinate_set(positions);
    for(std::size_t column=0;column<n;++column) {
        result.values.push_back(hermitian?Complex(values[column].real()):values[column]);
        result.vectors.emplace_back(basis.vectors.view(n,1,column*n),coordinates,dimension,1);
    }
    result.largest_block=std::max(result.largest_block,n);
    result.numerical_elements+=n*n;
    ++result.blocks;
}

SpectrumPtr prepare(Context&,const Expr&,bool,std::size_t);
std::shared_ptr<Spectrum> factor_spectrum(Context& context,const Expr& expression,bool hermitian,
                                         std::size_t depth) {
    const auto space=expression->source;
    auto groups=structure::independent_terms(space,{expression},{});
    if(groups.empty()) {
        auto local=structure::local_terms(space,{expression},{});
        if(!local)return {};
        structure::IndependentTerms part;
        part.axes=local->axes;part.space=local->space;part.coherent=local->coherent;
        groups.push_back(std::move(part));
    }
    const auto leaves=algebra::factors(space);
    std::vector<bool> covered(leaves.size(),false);
    for(const auto& group:groups)for(auto axis:group.axes)covered.at(axis)=true;
    for(std::size_t axis=0;axis<leaves.size();++axis)if(!covered[axis]) {
        structure::IndependentTerms part;part.axes={axis};part.space=leaves[axis];
        part.coherent={algebra::zero_expression(part.space)};groups.push_back(std::move(part));
    }
    if(groups.size()<2)return {};
    auto result=std::make_shared<Spectrum>();result->space=space;
    for(const auto& group:groups) {
        auto local=algebra::zero_expression(group.space);
        for(const auto& term:group.coherent)local=algebra::binary_expression("add",local,term);
        auto factor=prepare(context,local,hermitian,depth+1);
        result->factors.push_back(factor);
        result->numerical_elements+=factor->numerical_elements;
        result->largest_block=std::max(result->largest_block,factor->largest_block);
        result->residual=std::max(result->residual,factor->residual);
        result->orthogonality=std::max(result->orthogonality,factor->orthogonality);
        result->blocks+=factor->blocks;
        result->product_factors+=std::max(std::size_t{1},factor->product_factors);
    }
    const auto dimension=space.numeric_dim();
    result->values.reserve(dimension);result->combinations.reserve(dimension);
    for(std::size_t index=0;index<dimension;++index) {
        auto remaining=index;Complex value{};std::vector<std::size_t> choices(groups.size());
        for(std::size_t reverse=groups.size();reverse>0;--reverse) {
            const auto axis=reverse-1,count=result->factors[axis]->values.size();
            choices[axis]=remaining%count;remaining/=count;
            value+=result->factors[axis]->values[choices[axis]];
        }
        if(!finite(value))throw std::runtime_error("joint eigenvalue is nonfinite");
        result->values.push_back(value);result->combinations.push_back(std::move(choices));
    }
    sort_spectrum(*result,hermitian);record_storage(*result,*context.runtime);
    return result;
}

SpectrumPtr prepare(Context& context,const Expr& expression,bool hermitian,std::size_t depth) {
    if(depth>64)throw std::length_error("eigendecomposition factor depth exceeded");
    auto& rt=*context.runtime;
    const auto dimension=expression->source.numeric_dim();
    if(algebra::factors(expression->source).size()>1) {
        try {if(auto result=factor_spectrum(context,expression,hermitian,depth))return result;}
        catch(const NonHermitian&) {
            // Separate local imaginary identity shifts can cancel in the full
            // sum. A failed local check cannot reject the complete operator.
        }
    }
    auto result=std::make_shared<Spectrum>();result->space=expression->source;
    auto support=structure::expression_support(expression);
    std::vector<std::vector<std::size_t>> groups;
    if(support && !support->unknown && support->entries.size()<checked_area(dimension,dimension)) {
        std::vector<std::vector<std::size_t>> edges;edges.reserve(dimension+support->entries.size());
        for(std::size_t i=0;i<dimension;++i)edges.push_back({i});
        for(const auto& [row,column]:support->entries)if(row!=column)edges.push_back({row,column});
        groups=structure::support_components(edges);
    }
    if(groups.size()>1) {
        // The graph is formed from exact conservative support, never from the
        // numerical zeros in these values. Off-block equations remain present.
        auto numbers=structure::sparse_coordinates(expression,[&](const Expr& e){return context.scalar(e);});
        std::optional<Resident> resident;
        auto local_matrix=[&](const std::vector<std::size_t>& rows) {
            const auto n=rows.size();require_dense_capacity(rt,n);
            if(numbers) {
                std::vector<Complex> data(n*n);
                for(std::size_t j=0;j<n;++j)for(std::size_t i=0;i<n;++i) {
                    auto found=numbers->find({rows[i],rows[j]});
                    if(found!=numbers->end())data[i+n*j]=found->second;
                }
                return rt.upload(n,n,data.data());
            }
            if(!resident)resident=context.resident(expression);
            std::vector<Index> positions;positions.reserve(n*n);
            for(auto column:rows)for(auto row:rows)positions.push_back(row+dimension*column);
            return gather(rt,*resident,positions,n,n);
        };
        // Read singleton eigenvalues in one batch, including on CUDA. This
        // preserves storage precision without one device round trip per state.
        std::vector<Index> diagonal;
        for(const auto& rows:groups)if(rows.size()==1)diagonal.push_back(rows[0]+dimension*rows[0]);
        std::vector<Complex> diagonal_values;
        Array unit;
        if(!diagonal.empty()) {
            Array packed;
            if(numbers) {
                std::vector<Complex> data(diagonal.size());
                for(std::size_t i=0;i<diagonal.size();++i) {
                    const auto row=std::size_t(diagonal[i])%dimension;
                    auto found=numbers->find({row,row});if(found!=numbers->end())data[i]=found->second;
                }
                packed=rt.upload(data.size(),1,data.data());
            } else {
                if(!resident)resident=context.resident(expression);
                packed=gather(rt,*resident,diagonal,diagonal.size());
            }
            diagonal_values=rt.download(packed);
            const Complex one=1.;unit=rt.upload(1,1,&one);
            // All coordinate basis vectors share this one resident value.
            result->numerical_elements+=1;
        }
        std::size_t singleton=0;
        for(const auto& rows:groups) {
            std::vector<Index> positions(rows.begin(),rows.end());
            if(rows.size()==1) {
                const auto value=diagonal_values[singleton++];
                if(!finite(value))throw std::invalid_argument("eigendecomposition requires finite coefficients");
                const auto tol=tolerance(rt,1);
                if(hermitian && std::abs(value.imag())>tol*std::max(std::abs(value),std::numeric_limits<double>::min()))
                    throw NonHermitian("eigh requires a Hermitian operator within the selected precision");
                result->values.push_back(hermitian?Complex(value.real()):value);
                result->vectors.emplace_back(unit,coordinate_set(std::move(positions)),dimension,1);
                result->largest_block=std::max(std::size_t{1},result->largest_block);
                ++result->blocks;
            } else decompose_block(context,*result,local_matrix(rows),positions,hermitian);
        }
    } else {
        require_dense_capacity(rt,dimension);
        auto matrix=context.dense(expression);
        std::vector<Index> positions(dimension);std::iota(positions.begin(),positions.end(),0);
        decompose_block(context,*result,matrix,positions,hermitian);
    }
    sort_spectrum(*result,hermitian);record_storage(*result,rt);
    return result;
}

SpectrumPtr select(SpectrumPtr full,std::size_t count,bool largest,Runtime& rt) {
    if(count>=full->values.size())return full;
    auto result=std::make_shared<Spectrum>(*full);
    const auto first=largest?full->values.size()-count:0;
    result->values.assign(full->values.begin()+first,full->values.begin()+first+count);
    if(!full->vectors.empty())result->vectors.assign(full->vectors.begin()+first,full->vectors.begin()+first+count);
    if(!full->combinations.empty())result->combinations.assign(full->combinations.begin()+first,full->combinations.begin()+first+count);
    record_storage(*result,rt);return result;
}

SpectrumPtr validate_selected(Context& context,const Expr& expression,SpectrumPtr spectrum,
    double norm,double rtol,double atol) {
    if(!spectrum->factors.empty())return spectrum;
    auto result=std::make_shared<Spectrum>(*spectrum);auto& rt=*context.runtime;Array scaled;
    for(std::size_t j=0;j<result->vectors.size();++j) {
        const auto applied=context.apply_left(expression,result->vectors[j]);
        const auto residual=linear(rt,{applied,result->vectors[j]},{1.,-result->values[j]});
        const double error=runtime_ops::balanced_norm(rt,residual.values,scaled);
        if(error>atol+rtol*norm)
            throw std::runtime_error("partial eigenpair failed the requested original-action residual tolerance");
        result->residual=std::max(result->residual,error/std::max(norm,std::numeric_limits<double>::min()));
    }
    return result;
}

SpectrumPtr prepare_partial(Context&,const Expr&,std::size_t,bool,double,double,std::size_t,
    const structure::SparseEntries* prepared_coefficients=nullptr);
std::vector<Expr> states(Context&,const Spectrum&);

long double compensated_sum(const std::vector<long double>& values) {
    long double sum=0,correction=0;
    for(const auto value:values) {
        const auto next=sum+value;
        correction+=std::abs(sum)>=std::abs(value)?(sum-next)+value:(value-next)+sum;
        sum=next;
    }
    return sum+correction;
}

SpectrumPtr partial_factors(Context& context,const Expr& expression,std::size_t count,bool largest,
    double rtol,double atol,std::size_t depth) {
    const auto space=expression->source;
    auto groups=structure::independent_terms(space,{expression},{});
    if(groups.empty()) {
        auto local=structure::local_terms(space,{expression},{});
        if(!local)return {};
        structure::IndependentTerms part;
        part.axes=local->axes;part.space=local->space;part.coherent=local->coherent;
        groups.push_back(std::move(part));
    }
    const auto leaves=algebra::factors(space);
    std::vector<bool> covered(leaves.size());
    for(const auto& group:groups)for(auto axis:group.axes)covered.at(axis)=true;
    for(std::size_t axis=0;axis<leaves.size();++axis)if(!covered[axis]) {
        structure::IndependentTerms part;part.axes={axis};part.space=leaves[axis];
        part.coherent={algebra::zero_expression(part.space)};groups.push_back(std::move(part));
    }
    if(groups.size()<2)return {};
    auto result=std::make_shared<Spectrum>();result->space=space;
    std::vector<Expr> locals;
    std::vector<structure::SparseEntries> local_coefficients;
    std::vector<long double> shifts,plus,minus,absolute_bounds;
    for(const auto& group:groups) {
        auto local=algebra::zero_expression(group.space);
        for(const auto& term:group.coherent)local=algebra::binary_expression("add",local,term);
        const auto numbers=structure::sparse_coordinates(local,[&](const Expr& e){return context.scalar(e);});
        if(!numbers)return {}; // No unverified whole-system error scale.
        const auto n=group.space.numeric_dim();std::vector<long double> offdiagonal(n),diagonal(n);
        for(const auto& [where,value]:*numbers) {
            const auto stored=value;
            if(!finite(stored))throw std::invalid_argument("partial eigendecomposition requires finite coefficients");
            if(where.first==where.second)diagonal[where.second]=stored.real();
            else offdiagonal[where.second]+=std::abs(stored);
        }
        long double positive=-std::numeric_limits<long double>::infinity(),negative=positive,absolute=0;
        for(std::size_t i=0;i<n;++i) {
            positive=std::max(positive,offdiagonal[i]+diagonal[i]);
            negative=std::max(negative,offdiagonal[i]-diagonal[i]);
            absolute=std::max(absolute,offdiagonal[i]+std::abs(diagonal[i]));
        }
        plus.push_back(positive);minus.push_back(negative);absolute_bounds.push_back(absolute);
        // Center before numerical action/decomposition. Restoring each large
        // local eigenvalue separately would lose a small joint energy when
        // independent real identity shifts cancel.
        const auto shift=diagonal.front();shifts.push_back(shift);
        auto coefficients=*numbers;
        if(shift!=0) {
            // Complete mathematical coordinates have already been assembled.
            // Center those coefficients BEFORE the Runtime precision cast;
            // summing two separately cast large matrices would erase small
            // level splittings in FP32. Retain every support slot plus every
            // diagonal, including rounded zeros: this is numerical preparation,
            // not a proof that a coefficient or rank has vanished.
            std::map<Index,Complex> centered;
            for(const auto& [where,value]:*numbers)centered[Index(where.first+n*where.second)]=value;
            for(std::size_t i=0;i<n;++i) {
                centered[Index(i+n*i)]-=double(shift);coefficients[{i,i}]-=double(shift);
            }
            std::vector<Index> positions;std::vector<Complex> values;
            positions.reserve(centered.size());values.reserve(centered.size());
            for(const auto& [where,value]:centered){positions.push_back(where);values.push_back(value);}
            const Resident prepared(context.runtime->upload(values.size(),1,values.data()),
                coordinate_set(std::move(positions)),n,n);
            local=context.buffer(prepared,group.space,group.space);
        }
        local_coefficients.push_back(std::move(coefficients));
        locals.push_back(std::move(local));
    }
    // For a Hermitian Kronecker sum the off-diagonal column supports of the
    // independent terms are disjoint. Hence its one-norm is
    // max(sum_i max_j(c_ij+d_ij), sum_i max_j(c_ij-d_ij)). Ignoring an accepted
    // tiny imaginary diagonal makes this a conservative LOWER error scale.
    // Unlike sum_i ||A_i||, the formula retains cancellation of identity shifts.
    const auto scale_roundoff=32*std::numeric_limits<long double>::epsilon()*
        groups.size()*compensated_sum(absolute_bounds);
    const auto norm=std::max(0.L,std::max(compensated_sum(plus),compensated_sum(minus))-scale_roundoff);
    const auto budget=static_cast<long double>(atol)+static_cast<long double>(rtol)*norm;
    const auto local_atol=double(budget/(4*groups.size()));
    for(std::size_t g=0;g<groups.size();++g) {
        const auto& group=groups[g];const auto& local=locals[g];
        // No combination among the first k sums can require a local index
        // beyond k. Ties permit any k vectors in the boundary eigenspace.
        auto factor=prepare_partial(context,local,std::min(count,group.space.numeric_dim()),largest,
                                    std::numeric_limits<double>::min(),local_atol,depth+1,&local_coefficients[g]);
        result->factors.push_back(factor);
        result->numerical_elements+=factor->numerical_elements;
        result->largest_block=std::max(result->largest_block,factor->largest_block);
        result->residual=std::max(result->residual,factor->residual);
        result->orthogonality=std::max(result->orthogonality,factor->orthogonality);
        result->blocks+=factor->blocks;
        result->product_factors+=std::max(std::size_t{1},factor->product_factors);
        result->krylov_iterations+=factor->krylov_iterations;
        result->max_krylov_dimension=std::max(result->max_krylov_dimension,factor->max_krylov_dimension);
    }
    struct Choice {long double value;std::vector<std::size_t> indices;};
    const auto compare=[&](const Choice& a,const Choice& b) {
        if(a.value!=b.value)return largest?a.value<b.value:a.value>b.value;
        return a.indices>b.indices;
    };
    std::priority_queue<Choice,std::vector<Choice>,decltype(compare)> heap(compare);
    std::set<std::vector<std::size_t>> visited;
    const auto physical_index=[&](std::size_t axis,std::size_t rank) {
        return largest?result->factors[axis]->values.size()-1-rank:rank;
    };
    const auto insert=[&](std::vector<std::size_t> indices) {
        if(!visited.insert(indices).second)return;
        std::vector<long double> terms{compensated_sum(shifts)};
        for(std::size_t axis=0;axis<indices.size();++axis)
            terms.push_back(result->factors[axis]->values[physical_index(axis,indices[axis])].real());
        const auto value=compensated_sum(terms);
        if(!std::isfinite(value))throw std::runtime_error("joint partial eigenvalue is nonfinite");
        heap.push({value,std::move(indices)});
    };
    insert(std::vector<std::size_t>(groups.size()));
    std::vector<long double> unrounded;
    while(result->values.size()<count&&!heap.empty()) {
        auto item=heap.top();heap.pop();result->values.emplace_back(double(item.value));unrounded.push_back(item.value);
        auto actual=item.indices;
        for(std::size_t axis=0;axis<actual.size();++axis)actual[axis]=physical_index(axis,actual[axis]);
        result->combinations.push_back(std::move(actual));
        for(std::size_t axis=0;axis<groups.size();++axis) {
            auto next=item.indices;
            if(++next[axis]<result->factors[axis]->values.size())insert(std::move(next));
        }
    }
    // Form every term of the complete residual, including the rounding of the
    // joint eigenvalue, in the existing ProductView. Local residual vectors are
    // centered and evaluated before the Gram contraction, so a large identity
    // never enters a subtraction of two squared full-system norms.
    std::vector<std::vector<Expr>> local_states,local_residuals;
    ProductPartition partition;
    for(std::size_t g=0;g<groups.size();++g) {
        local_states.push_back(states(context,*result->factors[g]));
        std::vector<Expr> residuals;
        for(std::size_t j=0;j<local_states.back().size();++j) {
            const auto vector=context.resident(local_states.back()[j]);
            const auto applied=context.apply_left(locals[g],vector);
            const auto residual=linear(*context.runtime,{applied,vector},{1.,-result->factors[g]->values[j]});
            residuals.push_back(context.buffer(residual,Space::unit(),groups[g].space));
        }
        local_residuals.push_back(std::move(residuals));partition.emplace_back(Space::unit(),groups[g].space);
    }
    for(std::size_t j=0;j<result->values.size();++j) {
        std::vector<Expr> factors;
        for(std::size_t g=0;g<groups.size();++g)factors.push_back(local_states[g][result->combinations[j][g]]);
        std::vector<ProductTerm> terms;
        for(std::size_t g=0;g<groups.size();++g) {
            auto parts=factors;parts[g]=local_residuals[g][result->combinations[j][g]];
            terms.push_back({algebra::numeric_scalar(1.),std::move(parts)});
        }
        const auto correction=double(unrounded[j]-static_cast<long double>(result->values[j].real()));
        if(correction!=0)terms.push_back({algebra::numeric_scalar(correction),std::move(factors)});
        const ProductView residual(Space::unit(),space,partition,std::move(terms));
        const auto logarithm=log_frobenius_norm(context,product_expression(residual));
        const auto log_budget=budget>0?std::log(budget):-std::numeric_limits<long double>::infinity();
        if(logarithm>log_budget)
            throw std::runtime_error("partial tensor eigenpair failed the complete structured residual tolerance");
        if(norm>0)result->residual=std::max(result->residual,std::exp(logarithm-std::log(double(norm))));
    }
    sort_spectrum(*result,true);record_storage(*result,*context.runtime);return result;
}

void partial_block(Context& context,Spectrum& result,const structure::SparseEntries& original,
    const std::vector<Index>& positions,std::size_t count,bool largest,double rtol,double atol) {
    auto& rt=*context.runtime;const auto n=positions.size();
    if(n<=64||count>=n/3) {
        require_dense_capacity(rt,n);
        std::vector<Complex> values(n*n);
        for(const auto& [where,value]:original)values[where.first+n*where.second]=value;
        Spectrum local;local.space=result.space;
        const auto matrix=rt.upload(n,n,values.data());
        decompose_block(context,local,matrix,positions,true);
        sort_spectrum(local,true);
        const auto first=largest?local.values.size()-count:0;
        const auto norm=rt.one_norm(matrix);Array scaled;
        for(std::size_t i=first;i<first+count;++i) {
            auto residual=rt.empty(n,1);
            rt.gemm(residual,matrix,local.vectors[i].values,false,false,1.,0.);
            rt.linear(residual,{residual,local.vectors[i].values},{1.,-local.values[i]});
            const auto error=runtime_ops::balanced_norm(rt,residual,scaled);
            if(error>atol+rtol*norm)
                throw std::runtime_error("partial eigenpair failed the requested original-action residual tolerance");
            result.absolute_residual=std::max(result.absolute_residual,error);
            result.values.push_back(local.values[i]);result.vectors.push_back(local.vectors[i]);
        }
        result.largest_block=std::max(result.largest_block,local.largest_block);
        result.numerical_elements+=local.numerical_elements;result.blocks+=local.blocks;
        result.residual=std::max(result.residual,local.residual);
        result.orthogonality=std::max(result.orthogonality,local.orthogonality);
        return;
    }
    structure::SparseEntries stored;
    for(const auto& [where,value]:original) {
        const auto z=rt.fp32?Complex(std::complex<float>(value)):value;
        if(!finite(z))throw std::invalid_argument("partial eigendecomposition requires finite coefficients");
        stored[where]=z;
    }
    structure::SparseEntries symmetric=stored;
    for(const auto& [where,value]:stored)symmetric.try_emplace({where.second,where.first},0.);
    std::vector<double> defects(n),column_norms(n);
    const double sign=largest?-1.:1.;
    for(auto& [where,value]:symmetric) {
        const auto direct=stored.find(where),dual=stored.find({where.second,where.first});
        const Complex a=direct==stored.end()?Complex{}:direct->second;
        const Complex b=dual==stored.end()?Complex{}:std::conj(dual->second);
        defects[where.second]+=std::abs(a-b);column_norms[where.second]+=std::abs(a);
        value=sign*(.5*a+.5*b);
        if(rt.fp32)value=Complex(std::complex<float>(value));
    }
    const auto norm=*std::max_element(column_norms.begin(),column_norms.end());
    if(*std::max_element(defects.begin(),defects.end())>tolerance(rt,n)*std::max(norm,std::numeric_limits<double>::min()))
        throw NonHermitian("eigh requires a Hermitian operator within the selected precision");
    if(norm==0) {
        const Complex one=1.;auto unit=rt.upload(1,1,&one);
        for(std::size_t i=0;i<count;++i) {
            result.values.emplace_back(0.);
            result.vectors.emplace_back(unit,coordinate_set({positions[i]}),result.space.numeric_dim(),1);
        }
        ++result.numerical_elements;++result.blocks;result.largest_block=std::max(result.largest_block,n);return;
    }
    if(!rt.supports_hermitian_inertia())
        throw std::runtime_error("partial sparse eigenvalue count validation is unavailable on this Runtime");
    const auto symmetric_csr=structure::csr_entries(n,symmetric);
    auto action=sparse_action(rt,n,n,stored);
    auto search_action=sparse_action(rt,n,n,symmetric);
    OperatorAction::Scratch action_scratch,search_scratch;
    EigenAction apply=[&](Array& out,const Array& in){action.apply(rt,out,in,false,action_scratch,sign);};
    EigenAction search=[&](Array& out,const Array& in){search_action.apply(rt,out,in,false,search_scratch);};
    SparseFactorization inverse;
    if(rt.supports_sparse_factor()) {
        // A shift below the Gershgorin enclosure is outside the entire
        // Hermitian spectrum. The existing complete-domain LU and checked
        // solve provide an optional accelerator, never acceptance evidence.
        std::vector<double> radii(n),diagonal(n);
        for(const auto& [where,value]:symmetric)
            if(where.first==where.second)diagonal[where.first]=value.real();
            else radii[where.first]+=std::abs(value);
        double lower=std::numeric_limits<double>::infinity();
        for(std::size_t i=0;i<n;++i)lower=std::min(lower,diagonal[i]-radii[i]);
        const double margin=std::max(norm*std::sqrt(runtime_ops::storage_epsilon(rt)),std::numeric_limits<double>::min());
        const double shift=lower-margin;
        auto shifted=symmetric;for(std::size_t i=0;i<n;++i)shifted[{i,i}]-=shift;
        const auto csr=structure::csr_entries(n,shifted);
        try {inverse=rt.sparse_factor(n,csr.offsets,csr.columns,csr.values,64u<<20);}
        catch(const std::runtime_error&) { /* Direct action retains its own convergence contract. */ }
        if(inverse.storage)search=[&](Array& out,const Array& in) {
            auto solved=rt.sparse_solve(inverse,in);runtime_ops::copy_to(rt,out,solved);
        };
    }
    const EigenvalueCount count_below=[&](double shift,std::size_t expected) {
        const auto inertia=rt.hermitian_inertia(n,symmetric_csr.offsets,symmetric_csr.columns,
                                                symmetric_csr.values,shift,64u<<20);
        return inertia.available&&inertia.negative==expected;
    };
    const auto pairs=partial_hermitian_eigenpairs(rt,n,count,apply,search,count_below,norm,rtol,atol);
    const auto dimension=result.space.numeric_dim();
    auto coordinates=n==dimension?CoordinatePtr{}:coordinate_set(positions);
    for(std::size_t i=0;i<count;++i) {
        result.values.emplace_back(sign*pairs.values[i]);
        result.vectors.emplace_back(pairs.vectors.view(n,1,i*n),coordinates,dimension,1);
    }
    result.largest_block=std::max(result.largest_block,n);result.numerical_elements+=n*count;++result.blocks;
    result.residual=std::max(result.residual,pairs.relative_residual);
    result.absolute_residual=std::max(result.absolute_residual,pairs.relative_residual*norm);
    result.orthogonality=std::max(result.orthogonality,pairs.orthogonality);
    result.krylov_iterations+=pairs.iterations;
    result.max_krylov_dimension=std::max(result.max_krylov_dimension,pairs.subspace_dimension);
}

SpectrumPtr prepare_partial(Context& context,const Expr& expression,std::size_t count,bool largest,
    double rtol,double atol,std::size_t depth,const structure::SparseEntries* prepared_coefficients) {
    if(depth>64)throw std::length_error("partial eigendecomposition factor depth exceeded");
    const auto dimension=expression->source.numeric_dim();auto& rt=*context.runtime;
    const auto dense_partial=[&]() {
        auto result=select(prepare(context,expression,true,depth),count,largest,rt);
        // This path has already admitted complete local storage. Honor the
        // partial request's residual budget even when a complete local solve
        // is the less expensive numerical method.
        if(result->factors.empty()) {
            double norm=0;
            const auto numbers=prepared_coefficients?std::optional<structure::SparseEntries>(*prepared_coefficients):
                structure::sparse_coordinates(expression,[&](const Expr& e){return context.scalar(e);});
            if(numbers) {
                std::vector<double> sums(dimension);
                for(const auto& [where,value]:*numbers)sums[where.second]+=std::abs(rt.fp32?Complex(std::complex<float>(value)):value);
                norm=*std::max_element(sums.begin(),sums.end());
            } else norm=rt.one_norm(context.dense(expression));
            result=validate_selected(context,expression,result,norm,rtol,atol);
        }
        return result;
    };
    if(algebra::factors(expression->source).size()>1) {
        try {if(auto factors=partial_factors(context,expression,count,largest,rtol,atol,depth))return factors;}
        catch(const NonHermitian&) { /* Local identity shifts can cancel in the original sum. */ }
    }
    if(count>=dimension)return dense_partial();
    if(dimension<=64||count>=dimension/3)return dense_partial();
    const auto numbers=prepared_coefficients?std::optional<structure::SparseEntries>(*prepared_coefficients):
        structure::sparse_coordinates(expression,[&](const Expr& e){return context.scalar(e);});
    if(!numbers) {
        if(dimension<=256)return dense_partial();
        throw std::runtime_error("partial global spectrum requires complete sparse coefficients or exact factors/blocks; unverified matrix-free Ritz values are not returned as global extrema");
    }
    // Krylov plus a sparse count factor has no storage advantage once the
    // coefficients are dense. Keep the existing bounded dense provider there.
    if(numbers->size()>checked_area(dimension,dimension)/8)return dense_partial();
    auto result=std::make_shared<Spectrum>();result->space=expression->source;
    const auto support=structure::expression_support(expression);
    std::vector<std::vector<std::size_t>> groups;
    if(support&&!support->unknown&&support->entries.size()<checked_area(dimension,dimension)) {
        std::vector<std::vector<std::size_t>> edges;edges.reserve(dimension+support->entries.size());
        for(std::size_t i=0;i<dimension;++i)edges.push_back({i});
        for(const auto& [row,column]:support->entries)if(row!=column)edges.push_back({row,column});
        groups=structure::support_components(edges);
    }
    if(groups.size()<=1) {
        std::vector<Index> positions(dimension);std::iota(positions.begin(),positions.end(),0);
        partial_block(context,*result,*numbers,positions,count,largest,rtol,atol);
    } else {
        std::vector<std::size_t> component(dimension),local_index(dimension);
        for(std::size_t g=0;g<groups.size();++g)for(std::size_t i=0;i<groups[g].size();++i) {
            component[groups[g][i]]=g;local_index[groups[g][i]]=i;
        }
        std::vector<structure::SparseEntries> entries(groups.size());
        for(const auto& [where,value]:*numbers)
            entries[component[where.first]][{local_index[where.first],local_index[where.second]}]=value;
        // Every block participates in the ordering evidence, but only blocks
        // whose Gershgorin enclosure can still meet the kth candidate need an
        // eigensolve. This also avoids building all diagonal eigenstates.
        std::vector<double> lower(groups.size());
        double selection_scale=0;
        for(std::size_t g=0;g<groups.size();++g) {
            const auto n=groups[g].size();std::vector<long double> radii(n),diagonal(n),norms(n),defects(n);
            structure::SparseEntries stored;
            for(const auto& [where,value]:entries[g])stored[where]=rt.fp32?Complex(std::complex<float>(value)):value;
            auto complete=stored;
            for(const auto& [where,value]:stored)complete.try_emplace({where.second,where.first},0.);
            for(const auto& [where,ignored]:complete) {
                const auto a=stored.find(where),b=stored.find({where.second,where.first});
                const auto direct=a==stored.end()?Complex{}:a->second;
                const auto dual=b==stored.end()?Complex{}:std::conj(b->second);
                if(!finite(direct)||!finite(dual))throw std::invalid_argument("partial eigendecomposition requires finite coefficients");
                const auto value=.5*direct+.5*dual;
                norms[where.second]+=std::abs(direct);defects[where.second]+=std::abs(direct-dual);
                if(where.first==where.second)diagonal[where.first]=(largest?-1.:1.)*value.real();
                else radii[where.first]+=std::abs(value);
            }
            const auto norm=*std::max_element(norms.begin(),norms.end());
            selection_scale=std::max(selection_scale,double(norm));
            if(*std::max_element(defects.begin(),defects.end())>tolerance(rt,n)*std::max(norm,static_cast<long double>(std::numeric_limits<double>::min())))
                throw NonHermitian("eigh requires a Hermitian operator within the selected precision");
            long double bound=std::numeric_limits<long double>::infinity();
            for(std::size_t i=0;i<n;++i)bound=std::min(bound,diagonal[i]-radii[i]);
            lower[g]=std::nextafter(double(bound-64*std::numeric_limits<double>::epsilon()*norm),-std::numeric_limits<double>::infinity());
        }
        std::vector<std::size_t> order(groups.size());std::iota(order.begin(),order.end(),0);
        std::stable_sort(order.begin(),order.end(),[&](auto a,auto b){return lower[a]<lower[b];});
        Array unit;
        for(const auto g:order) {
            if(result->values.size()>=count) {
                sort_spectrum(*result,true);
                const auto cutoff=largest?-result->values[result->values.size()-count].real():result->values[count-1].real();
                const auto margin=result->absolute_residual+128*runtime_ops::storage_epsilon(rt)*selection_scale;
                if(lower[g]>cutoff+margin)break;
            }
            std::vector<Index> positions(groups[g].begin(),groups[g].end());
            if(positions.size()==1) {
                if(!unit.storage){const Complex one=1.;unit=rt.upload(1,1,&one);++result->numerical_elements;}
                const auto found=entries[g].find({0,0});auto value=found==entries[g].end()?Complex{}:found->second;
                if(rt.fp32)value=Complex(std::complex<float>(value));
                result->values.emplace_back(value.real());
                result->absolute_residual=std::max(result->absolute_residual,std::abs(value.imag()));
                result->vectors.emplace_back(unit,coordinate_set(std::move(positions)),dimension,1);
                result->largest_block=std::max(result->largest_block,std::size_t{1});++result->blocks;
            } else partial_block(context,*result,entries[g],positions,std::min(count,positions.size()),largest,rtol,atol);
        }
    }
    sort_spectrum(*result,true);record_storage(*result,rt);
    std::vector<double> norms(dimension);
    for(const auto& [where,value]:*numbers)norms[where.second]+=std::abs(rt.fp32?Complex(std::complex<float>(value)):value);
    return validate_selected(context,expression,select(result,count,largest,rt),
        *std::max_element(norms.begin(),norms.end()),rtol,atol);
}

std::vector<Expr> states(Context& context,const Spectrum& spectrum) {
    std::vector<Expr> result;result.reserve(spectrum.values.size());
    if(spectrum.factors.empty()) {
        for(const auto& vector:spectrum.vectors)
            result.push_back(context.buffer(vector,Space::unit(),spectrum.space,true));
        return result;
    }
    std::vector<std::vector<Expr>> local;
    for(const auto& factor:spectrum.factors)local.push_back(states(context,*factor));
    for(const auto& choices:spectrum.combinations) {
        Expr value=local[0][choices[0]];
        for(std::size_t axis=1;axis<choices.size();++axis)
            value=algebra::tensor_expression(value,local[axis][choices[axis]]);
        result.push_back(algebra::with_scope(value));
    }
    return result;
}
}
struct SpectralCache {
    struct Entry {
        std::weak_ptr<const algebra::Expression> owner;
        std::uint64_t id;
        Space space;
        bool hermitian;
        std::size_t count;
        bool largest;
        double rtol,atol;
        SpectrumPtr spectrum;
        std::size_t bytes;
    };
    std::list<Entry> entries;
    std::size_t bytes=0;
};
std::size_t spectral_cache_bytes(const std::shared_ptr<SpectralCache>& cache) {
    return cache?cache->bytes:0;
}
SpectralResult eigendecomposition(Context& context,const Expr& input,const Space& space,bool hermitian,
    std::size_t count,bool largest,double rtol,double atol) {
    if(!input)throw std::invalid_argument("eigendecomposition requires an operator");
    ContextTransaction transaction(context,input);
    if(input->timed)throw std::invalid_argument("freeze a time-dependent operator with at_time before eigendecomposition");
    if(count&&!hermitian)throw std::invalid_argument("partial general non-Hermitian spectra are not supported");
    if(rtol==-1)rtol=context.runtime->fp32?8*std::numeric_limits<float>::epsilon():64*std::numeric_limits<double>::epsilon();
    if(!std::isfinite(rtol)||rtol<=0||!std::isfinite(atol)||atol<0)
        throw std::invalid_argument("eigenpair tolerances require finite rtol > 0 and atol >= 0");
    auto& cache=context.spectral_cache;
    if(!cache)cache=std::make_shared<SpectralCache>();
    SpectrumPtr spectrum;bool cached=false;
    for(auto it=cache->entries.begin();it!=cache->entries.end();) {
        if(it->owner.expired()) {cache->bytes-=it->bytes;it=cache->entries.erase(it);continue;}
        if(it->id==input->id && it->space==space && it->hermitian==hermitian &&
           it->count==count&&it->largest==largest&&it->rtol==rtol&&it->atol==atol) {
            spectrum=it->spectrum;cached=true;break;
        }
        ++it;
    }
    if(!spectrum) {
        const auto expression=space.is_empty()?algebra::resolve_ambient(input):algebra::place_square(input,space);
        if(!expression->endomorphism() || expression->source.is_unit())
            throw algebra::AlgebraError("ordinary eigendecomposition requires a Hilbert-space endomorphism");
        if(count>expression->source.numeric_dim())throw std::invalid_argument("requested eigenpair count exceeds the Hilbert dimension");
        spectrum=count?prepare_partial(context,expression,count,largest,rtol,atol,0):prepare(context,expression,hermitian,0);
        const auto bytes=spectrum->bytes+sizeof(SpectralCache::Entry);
        if(bytes<=cache_budget) {
            while(!cache->entries.empty() && (cache->bytes+bytes>cache_budget || cache->entries.size()>=64)) {
                cache->bytes-=cache->entries.front().bytes;cache->entries.pop_front();
            }
            cache->entries.push_back({input,input->id,space,hermitian,count,largest,rtol,atol,spectrum,bytes});cache->bytes+=bytes;
        }
    }
    return {spectrum->values,states(context,*spectrum),spectrum->largest_block,spectrum->numerical_elements,
            spectrum->product_factors,spectrum->blocks,spectrum->residual,spectrum->orthogonality,cached,
            spectrum->krylov_iterations,spectrum->max_krylov_dimension,count!=0};
}
} // namespace hb::execution
