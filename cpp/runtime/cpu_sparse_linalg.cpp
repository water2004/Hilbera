#include "cpu_sparse_linalg.hpp"
#include "host_blas.hpp"

#include <Eigen/SparseLU>

#include <algorithm>
#include <cmath>
#include <limits>

namespace hb::cpu_detail {
namespace {

template<class Real> using Scalar=std::complex<Real>;
template<class Real> using Sparse=Eigen::SparseMatrix<Scalar<Real>,Eigen::ColMajor,int>;
template<class Real> using Dense=Eigen::Matrix<Scalar<Real>,Eigen::Dynamic,Eigen::Dynamic,Eigen::ColMajor>;

// Eigen 3.4 keeps spare supernodal capacity alive after factorization. Charge
// that capacity, not merely nnz(L)+nnz(U), to the owning plan. This small
// provider adapter does not implement or alter sparse elimination.
template<class Real>
struct SparseLU : Eigen::SparseLU<Sparse<Real>,Eigen::COLAMDOrdering<int>> {
    int scale_exponent=0;
    Sparse<Real> original;
    std::vector<double> magnitudes;
    std::size_t storage_bytes() const {
        const auto& g=this->m_glu;
        constexpr auto scalar_bytes=sizeof(std::complex<Real>);
        const auto ints=g.xsup.size()+g.supno.size()+g.lsub.size()+g.xlusup.size()+
            g.xlsub.size()+g.usub.size()+g.xusub.size()+this->m_etree.size()+
            this->m_perm_c.indices().size()+this->m_perm_r.indices().size();
        return sizeof(*this)+std::size_t(ints)*sizeof(int)+
            std::size_t(g.lusup.size()+g.ucol.size())*scalar_bytes+
            std::size_t(this->m_mat.data().allocatedSize())*(scalar_bytes+sizeof(int))+
            std::size_t(this->m_mat.outerSize()+1)*sizeof(int)+
            std::size_t(original.data().allocatedSize())*(scalar_bytes+sizeof(int))+
            std::size_t(original.outerSize()+1)*sizeof(int)+magnitudes.capacity()*sizeof(double);
    }
};

template<class Real> bool finite(Scalar<Real> z) {
    return std::isfinite(z.real())&&std::isfinite(z.imag());
}

template<class Real> double component_max(Scalar<Real> z) {
    return std::max(std::abs(double(z.real())),std::abs(double(z.imag())));
}

template<class Real>
double inverse_norm(SparseLU<Real>& factor,int n) {
    using C=Scalar<Real>;
    std::vector<C> v(n),x(n);
    Real estimate=0;int kase=0,isave[3]={};
    // LACN2 drives both inverse and adjoint-inverse actions. The resulting
    // lower estimate of ||A^-1||_1 is a numerical condition estimate, not
    // a theorem about exact invertibility or a guaranteed forward-error bound.
    for(unsigned iteration=0;iteration<32;++iteration) {
        if constexpr(std::is_same_v<Real,double>)
            host_blas::lacn2(&n,v.data(),x.data(),&estimate,&kase,isave);
        else host_blas::lacn2_single(&n,v.data(),x.data(),&estimate,&kase,isave);
        if(kase==0)return double(estimate);
        Eigen::Map<const Dense<Real>> rhs(x.data(),n,1);
        Dense<Real> result;
        if(kase==1)result=factor.solve(rhs);
        else if(kase==2)result=factor.adjoint().solve(rhs);
        else throw std::runtime_error("invalid LAPACK inverse norm request");
        if(!result.allFinite())throw std::runtime_error("sparse matrix is numerically singular at the selected precision");
        std::copy_n(result.data(),n,x.data());
    }
    throw std::runtime_error("sparse inverse condition estimate did not terminate");
}

} // namespace

template<class Real>
SparseFactorization factor_sparse_lu(std::size_t rows,const std::vector<Index>& offsets,
    const std::vector<Index>& columns,const std::vector<Complex>& values,std::size_t budget) {
    using C=Scalar<Real>;
    if(!rows||rows>std::size_t((std::numeric_limits<int>::max)())||
       values.size()>std::size_t((std::numeric_limits<int>::max)()))
        throw std::invalid_argument("sparse factorization exceeds nonempty LP64 dimensions");
    if(offsets.size()!=rows+1||offsets.front()!=0||columns.size()!=values.size()||
       offsets.back()!=Index(values.size())||!std::is_sorted(offsets.begin(),offsets.end()))
        throw std::invalid_argument("invalid sparse factorization CSR");
    const auto n=static_cast<int>(rows);const auto nnz=values.size();
    // Account for Eigen's initial supernodal reservation (fillfactor=20),
    // CSC conversion and panel workspace before allocation. Pivoting can
    // create additional fill, so this is an admission estimate, not a hard
    // peak-memory cap. The actual retained capacity is checked below.
    const long double initial_fill=std::min<long double>(20.L*(nnz+1)/rows,rows)*rows;
    const long double estimated=2*initial_fill*sizeof(C)+
        (initial_fill+5.L*(nnz+1))*sizeof(int)+
        3.L*nnz*(sizeof(C)+sizeof(int))+nnz*sizeof(double)+
        rows*(192.L*sizeof(int)+24.L*sizeof(C));
    if(estimated>budget)return {};

    double maximum=0;
    std::vector<int> outer(rows+1,0),inner(nnz);
    for(std::size_t i=0;i<rows;++i) {
        Index previous=-1;
        for(Index p=offsets[i];p<offsets[i+1];++p) {
            const auto j=columns[p];
            if(j<=previous||j<0||std::size_t(j)>=rows)
                throw std::invalid_argument("sparse factorization requires sorted unique CSR columns");
            previous=j;++outer[std::size_t(j)+1];
            const C z=static_cast<C>(values[p]);
            if(!finite(z))throw std::runtime_error("nonfinite sparse factor matrix in selected precision");
            if(values[p]!=Complex{}&&z==C{})
                throw std::runtime_error("sparse coefficient underflows selected precision");
            maximum=std::max(maximum,component_max(z));
        }
    }
    if(maximum==0)throw std::runtime_error("sparse matrix is numerically singular");
    int exponent=0;std::frexp(maximum,&exponent);
    for(std::size_t j=0;j<rows;++j)outer[j+1]+=outer[j];
    auto cursor=outer;std::vector<C> coefficients(nnz);
    // Power-of-two scaling prevents condition estimation from overflowing
    // solely because all coefficients share an extreme physical scale.
    for(std::size_t i=0;i<rows;++i)for(Index p=offsets[i];p<offsets[i+1];++p) {
        const auto j=std::size_t(columns[p]);const auto slot=cursor[j]++;
        inner[slot]=static_cast<int>(i);const C z=static_cast<C>(values[p]);
        coefficients[slot]=C(std::ldexp(double(z.real()),-exponent),std::ldexp(double(z.imag()),-exponent));
        if(z!=C{}&&coefficients[slot]==C{})
            throw std::runtime_error("sparse coefficient scaling underflows selected precision");
    }
    double anorm=0;
    for(std::size_t j=0;j<rows;++j) {
        double sum=0;for(int p=outer[j];p<outer[j+1];++p)sum+=std::abs(static_cast<Complex>(coefficients[p]));
        anorm=std::max(anorm,sum);
    }
    Eigen::Map<const Sparse<Real>> mapped(n,n,static_cast<int>(nnz),outer.data(),inner.data(),coefficients.data());
    // A typed deleter survives type erasure and lets every consumer reject
    // factors from another precision/provider before accessing their storage.
    auto factor=std::shared_ptr<SparseLU<Real>>(new SparseLU<Real>,std::default_delete<SparseLU<Real>>{});
    factor->scale_exponent=exponent;
    factor->original=mapped;
    factor->magnitudes.reserve(nnz);
    for(const auto z:coefficients)factor->magnitudes.push_back(std::abs(static_cast<Complex>(z)));
    factor->analyzePattern(factor->original);
    factor->factorize(factor->original);
    if(factor->info()!=Eigen::Success||!finite(factor->logAbsDeterminant()))
        throw std::runtime_error("sparse matrix is numerically singular or its LU factorization failed: "+factor->lastErrorMessage());
    const auto bytes=factor->storage_bytes();
    if(bytes>budget)return {};
    const double ainv=inverse_norm(*factor,n);
    const double rcond=(1/anorm)/ainv;
    if(!std::isfinite(rcond)||rcond<=std::numeric_limits<Real>::epsilon())
        throw std::runtime_error("sparse matrix is numerically singular at the selected precision (inverse condition estimate)");
    return {std::move(factor),rows,bytes,rcond};
}

template<class Real>
void solve_sparse_lu(const SparseFactorization& prepared,Values<Real> rhs,
    std::size_t rows,std::size_t columns,Scalar<Real>* output) {
    using C=Scalar<Real>;
    if(!prepared.storage||rows!=prepared.dimension)
        throw std::invalid_argument("sparse solve dimension or factorization mismatch");
    if(!std::get_deleter<std::default_delete<SparseLU<Real>>>(prepared.storage))
        throw std::invalid_argument("sparse factorization belongs to another Runtime precision or provider");
    const auto& factor=*static_cast<const SparseLU<Real>*>(prepared.storage.get());
    // Bound each packed/residual dense slab independently of batch size.
    // There are two such slabs plus a temporary correction and O(rows) wide
    // accumulation vectors. Output storage belongs to the requesting batch.
    // Factors are reused across every chunk; analysis is never repeated.
    const std::size_t chunk=std::max<std::size_t>(1,(8u<<20)/(sizeof(C)*rows));
    for(std::size_t begin=0;begin<columns;begin+=chunk) {
        const auto count=std::min(chunk,columns-begin);
        Dense<Real> packed(rows,count);
        std::vector<int> rhs_exponents(count);
        for(std::size_t j=0;j<count;++j) {
            double maximum=0;
            for(std::size_t i=0;i<rows;++i) {
                const C z=rhs.template get<C>(i+(begin+j)*rows);
                if(!finite(z))throw std::runtime_error("nonfinite sparse RHS");
                maximum=std::max(maximum,component_max(z));
            }
            if(maximum)std::frexp(maximum,&rhs_exponents[j]);
            for(std::size_t i=0;i<rows;++i) {
                const C z=rhs.template get<C>(i+(begin+j)*rows);
                packed(i,j)=C(std::ldexp(double(z.real()),-rhs_exponents[j]),
                              std::ldexp(double(z.imag()),-rhs_exponents[j]));
                if(z!=C{}&&packed(i,j)==C{})
                    throw std::runtime_error("sparse RHS scaling underflows selected precision");
            }
        }
        if(!packed.allFinite())throw std::runtime_error("sparse RHS scaling exceeds selected precision");
        Eigen::Map<Dense<Real>> dest(output+begin*rows,rows,count);
        dest=factor.solve(packed);
        if(!dest.allFinite())throw std::runtime_error("nonfinite sparse LU solution");
        using Wide=std::conditional_t<std::is_same_v<Real,float>,double,long double>;
        using Z=std::complex<Wide>;
        Dense<Real> residual(rows,count);
        std::vector<Z> sums(rows);
        std::vector<Wide> magnitude(rows);
        bool accepted=false;
        std::vector<bool> pending(count,true);
        for(unsigned iteration=0;iteration<4;++iteration) {
            std::vector<std::size_t> failed;
            for(std::size_t j=0;j<count;++j) {
                if(!pending[j])continue;
                for(std::size_t i=0;i<rows;++i){sums[i]=Z(packed(i,j));magnitude[i]=std::abs(sums[i]);}
                for(int k=0;k<factor.original.outerSize();++k) {
                    const Z x=Z(dest(k,j));
                    const auto absolute=std::abs(x);
                    for(int p=factor.original.outerIndexPtr()[k];p<factor.original.outerIndexPtr()[k+1];++p) {
                        const auto row=std::size_t(factor.original.innerIndexPtr()[p]);
                        const auto a=factor.original.valuePtr()[p];
                        const Wide ar=a.real(),ai=a.imag();
                        // Components are known finite. Explicit widened
                        // products avoid the general complex-overflow helper
                        // on every sparse entry without weakening the check.
                        sums[row].real(sums[row].real()-(ar*x.real()-ai*x.imag()));
                        sums[row].imag(sums[row].imag()-(ar*x.imag()+ai*x.real()));
                        magnitude[row]+=Wide(factor.magnitudes[p])*absolute;
                    }
                }
                Wide backward=0;
                for(std::size_t i=0;i<rows;++i) {
                    const auto error=std::abs(sums[i]);
                    const auto ratio=magnitude[i]==0?(error==0?Wide(0):std::numeric_limits<Wide>::infinity()):error/magnitude[i];
                    backward=std::max(backward,ratio);residual(i,j)=C(sums[i]);
                }
                pending[j]=!std::isfinite(backward)||backward>8*std::numeric_limits<Real>::epsilon();
                if(pending[j])failed.push_back(j);
            }
            accepted=failed.empty();
            if(accepted)break;
            if(iteration==3)break;
            // Error budgets belong to individual RHS columns. Correcting an
            // already accepted column only repeats a sparse triangular solve
            // and can introduce extra rounding. The full matrix's factor and
            // inverse-condition checks are unchanged and precede this loop.
            // Ascending failed indices satisfy failed[j]>=j, so packing into
            // the existing residual slab never overwrites a future source.
            for(std::size_t j=0;j<failed.size();++j)
                if(j!=failed[j])residual.col(j)=residual.col(failed[j]);
            const auto selected=residual.leftCols(failed.size());
            if(!selected.allFinite())break;
            const Dense<Real> correction=factor.solve(selected);
            if(!correction.allFinite())break;
            for(std::size_t j=0;j<failed.size();++j)dest.col(failed[j])+=correction.col(j);
        }
        if(!accepted||!dest.allFinite())
            throw std::runtime_error("sparse LU failed componentwise backward-error refinement in the selected precision");
        // A'=2^-a A and B'_j=2^-b_j B_j. Restore X_j=2^(b_j-a)Y_j
        // after checking the componentwise residual in the scaled frame.
        for(std::size_t j=0;j<count;++j)for(std::size_t i=0;i<rows;++i) {
            const auto z=dest(i,j);const auto exponent=rhs_exponents[j]-factor.scale_exponent;
            dest(i,j)=C(std::ldexp(double(z.real()),exponent),std::ldexp(double(z.imag()),exponent));
            if(!finite(dest(i,j)))throw std::runtime_error("nonfinite sparse LU solution");
            if(z!=C{}&&dest(i,j)==C{})throw std::runtime_error("sparse LU solution underflows selected precision");
        }
    }
}

template SparseFactorization factor_sparse_lu<float>(std::size_t,const std::vector<Index>&,
    const std::vector<Index>&,const std::vector<Complex>&,std::size_t);
template SparseFactorization factor_sparse_lu<double>(std::size_t,const std::vector<Index>&,
    const std::vector<Index>&,const std::vector<Complex>&,std::size_t);
template void solve_sparse_lu<float>(const SparseFactorization&,Values<float>,std::size_t,std::size_t,std::complex<float>*);
template void solve_sparse_lu<double>(const SparseFactorization&,Values<double>,std::size_t,std::size_t,Complex*);

} // namespace hb::cpu_detail
