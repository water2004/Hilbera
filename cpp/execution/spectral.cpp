#include "execution/spectral.hpp"
#include "execution/products.hpp"
#include "algebra/placement.hpp"
#include "structure/lindblad.hpp"
#include "runtime/runtime_ops.hpp"

#include <algorithm>
#include <cmath>
#include <list>
#include <numeric>
#include <set>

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
    double residual=0,orthogonality=0;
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
        input=rt.empty(n,n);rt.linear(input,{matrix,dual},{.5,.5});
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
    auto defect=rt.empty(n,n),weighted=rt.empty(n,n);
    rt.gemm(defect,matrix,basis.vectors,false,false,1.,0.);
    double max_value=0;
    for(std::size_t column=0;column<n;++column) {
        auto target=weighted.view(n,1,column*n);
        rt.linear(target,{basis.vectors.view(n,1,column*n)},{values[column]});
        max_value=std::max(max_value,std::abs(values[column]));
    }
    rt.linear(defect,{defect,weighted},{1.,-1.});
    const auto denominator=(scale+max_value)*rt.one_norm(basis.vectors);
    const auto residual=rt.one_norm(defect)/std::max(denominator,std::numeric_limits<double>::min());
    if(!std::isfinite(residual) || residual>8*tol)
        throw std::runtime_error("eigendecomposition failed its backward-residual check");
    result.residual=std::max(result.residual,residual);
    if(hermitian) {
        rt.gemm(defect,basis.vectors,basis.vectors,true,false,1.,0.);
        auto identity=runtime_ops::identity(rt,n);
        rt.linear(defect,{defect,identity},{1.,-1.});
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
        SpectrumPtr spectrum;
        std::size_t bytes;
    };
    std::list<Entry> entries;
    std::size_t bytes=0;
};
std::size_t spectral_cache_bytes(const std::shared_ptr<SpectralCache>& cache) {
    return cache?cache->bytes:0;
}
SpectralResult eigendecomposition(Context& context,const Expr& input,const Space& space,bool hermitian) {
    if(!input)throw std::invalid_argument("eigendecomposition requires an operator");
    ContextTransaction transaction(context,input);
    if(input->timed)throw std::invalid_argument("freeze a time-dependent operator with at_time before eigendecomposition");
    auto& cache=context.spectral_cache;
    if(!cache)cache=std::make_shared<SpectralCache>();
    SpectrumPtr spectrum;bool cached=false;
    for(auto it=cache->entries.begin();it!=cache->entries.end();) {
        if(it->owner.expired()) {cache->bytes-=it->bytes;it=cache->entries.erase(it);continue;}
        if(it->id==input->id && it->space==space && it->hermitian==hermitian) {
            spectrum=it->spectrum;cached=true;break;
        }
        ++it;
    }
    if(!spectrum) {
        const auto expression=space.is_empty()?algebra::resolve_ambient(input):algebra::place_square(input,space);
        if(!expression->endomorphism() || expression->source.is_unit())
            throw algebra::AlgebraError("ordinary eigendecomposition requires a Hilbert-space endomorphism");
        spectrum=prepare(context,expression,hermitian,0);
        const auto bytes=spectrum->bytes+sizeof(SpectralCache::Entry);
        if(bytes<=cache_budget) {
            while(!cache->entries.empty() && (cache->bytes+bytes>cache_budget || cache->entries.size()>=64)) {
                cache->bytes-=cache->entries.front().bytes;cache->entries.pop_front();
            }
            cache->entries.push_back({input,input->id,space,hermitian,spectrum,bytes});cache->bytes+=bytes;
        }
    }
    return {spectrum->values,states(context,*spectrum),spectrum->largest_block,spectrum->numerical_elements,
            spectrum->product_factors,spectrum->blocks,spectrum->residual,spectrum->orthogonality,cached};
}
} // namespace hb::execution
