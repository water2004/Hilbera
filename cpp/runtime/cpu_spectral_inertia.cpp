#include "cpu_spectral_inertia.hpp"

#include <Eigen/SparseCholesky>

#include <algorithm>
#include <cmath>
#include <map>

namespace hb::cpu_detail {
namespace {
using Wide=std::complex<long double>;
using Sparse=Eigen::SparseMatrix<Complex,Eigen::ColMajor,int>;
using WideSparse=Eigen::SparseMatrix<Wide,Eigen::ColMajor,int>;
using RowSparse=Eigen::SparseMatrix<Complex,Eigen::RowMajor,int>;
using WideRowSparse=Eigen::SparseMatrix<Wide,Eigen::RowMajor,int>;
}

HermitianInertia sparse_hermitian_inertia(bool single,std::size_t dimension,
    const std::vector<Index>& offsets,const std::vector<Index>& columns,
    const std::vector<Complex>& values,double shift,std::size_t budget) {
    if(!dimension || dimension>std::size_t((std::numeric_limits<int>::max)()) ||
       offsets.size()!=dimension+1 || offsets.front()!=0 || offsets.back()!=Index(values.size()) ||
       columns.size()!=values.size() || !std::is_sorted(offsets.begin(),offsets.end()) || !std::isfinite(shift))
        throw std::invalid_argument("invalid Hermitian inertia CSR or shift");
    const auto n=static_cast<int>(dimension);
    // Both precision variants use widened diagnostic factorization, after
    // rounding the input to its actual Runtime precision. No state is moved.
    // The mathematical action, Ritz vectors and their residuals retain that
    // Runtime's precision and are checked separately by the caller.
    const auto stored=[&](Complex value) {
        return single?Complex(std::complex<float>(value)):value;
    };
    long double maximum=std::abs(static_cast<long double>(shift));
    for(const auto value:values) {
        const auto z=stored(value);
        if(!std::isfinite(z.real())||!std::isfinite(z.imag()))
            throw std::invalid_argument("Hermitian inertia requires finite stored coefficients");
        maximum=std::max(maximum,static_cast<long double>(std::abs(z)));
    }
    if(!maximum)return {};
    if((values.size()+dimension)*160.L+dimension*256.L>budget)return {};
    int exponent=0;std::frexp(maximum,&exponent);
    const auto scale=std::ldexp(1.L,-exponent);
    std::vector<Eigen::Triplet<Wide,int>> exact;
    exact.reserve(values.size()+dimension);
    for(int row=0;row<n;++row) {
        Index previous=-1;
        for(Index p=offsets[row];p<offsets[row+1];++p) {
            const auto column=columns[p];
            if(column<=previous||column<0||column>=n)
                throw std::invalid_argument("Hermitian inertia requires sorted unique CSR columns");
            previous=column;const auto z=stored(values[p]);
            exact.emplace_back(row,int(column),Wide(z.real(),z.imag())*scale);
        }
        exact.emplace_back(row,row,Wide(-static_cast<long double>(shift)*scale));
    }
    WideSparse original(n,n);original.setFromTriplets(exact.begin(),exact.end());
    Sparse matrix=original.cast<Complex>();
    Eigen::SimplicialLDLT<Sparse,Eigen::Lower,Eigen::AMDOrdering<int>> factor;
    factor.compute(matrix);
    if(factor.info()!=Eigen::Success)return {};
    const auto diagonal=factor.vectorD();
    long double smallest=std::numeric_limits<long double>::infinity();
    std::size_t negative=0;
    for(int i=0;i<n;++i) {
        const auto value=diagonal[i].real();
        if(!std::isfinite(value)||value==0||diagonal[i].imag()!=0)return {};
        smallest=std::min(smallest,std::abs(static_cast<long double>(value)));
        negative+=value<0;
    }
    Sparse lower=factor.matrixL();
    const auto retained=std::size_t(lower.nonZeros())*64u+std::size_t(original.nonZeros())*96u+dimension*256u;
    if(retained>budget)return {};
    // Eigen documents SimplicialLDLT for positive definite systems. An
    // indefinite candidate is NEVER accepted on its status code: independently
    // validate the complete congruence and a perturbation bound below. Zero or
    // unstable pivots, excessive fill, and an inconclusive bound decline it.
    long double products=0;
    for(int column=0;column<n;++column) {
        const auto count=lower.outerIndexPtr()[column+1]-lower.outerIndexPtr()[column];
        products+=static_cast<long double>(count)*count;
    }
    if(products>std::max<long double>(8e6L,budget/8))return {};
    WideRowSparse target=factor.permutationP()*original*factor.permutationPinv();
    RowSparse row_lower=lower;
    std::vector<long double> forward(n,1),backward(n,1);
    for(int column=0;column<n;++column)for(Sparse::InnerIterator it(lower,column);it;++it)
        if(it.row()>column)forward[it.row()]+=std::abs(it.value())*forward[column];
    for(int column=n-1;column>=0;--column)for(Sparse::InnerIterator it(lower,column);it;++it)
        if(it.row()>column)backward[column]+=std::abs(it.value())*backward[it.row()];
    const auto infinity=*std::max_element(forward.begin(),forward.end());
    const auto one=*std::max_element(backward.begin(),backward.end());
    const auto inverse_bound=infinity*one/smallest;
    if(!std::isfinite(inverse_bound))return {};
    long double residual=0,norm=0;
    for(int row=0;row<n;++row) {
        std::map<int,Wide> difference;
        long double magnitude=0,row_norm=0;
        std::size_t operations=0;
        for(WideRowSparse::InnerIterator it(target,row);it;++it) {
            difference[it.col()]-=it.value();row_norm+=std::abs(it.value());
        }
        for(RowSparse::InnerIterator left(row_lower,row);left;++left) {
            const int column=left.col();
            const Wide a=Wide(left.value())*static_cast<long double>(diagonal[column].real());
            for(Sparse::InnerIterator right(lower,column);right;++right) {
                const Wide product=a*std::conj(Wide(right.value()));
                difference[right.row()]+=product;magnitude+=std::abs(product);++operations;
            }
        }
        long double error=0;for(const auto& entry:difference)error+=std::abs(entry.second);
        // This is numerical validation, not interval arithmetic. Inflate the
        // widened accumulation error before applying the congruence theorem.
        error+=32*std::numeric_limits<long double>::epsilon()*(operations+1)*(magnitude+row_norm);
        residual=std::max(residual,error);norm=std::max(norm,row_norm);
    }
    const auto perturbation=residual*inverse_bound;
    if(!std::isfinite(perturbation)||perturbation>=.125L)return {};
    return {true,negative,std::size_t(lower.nonZeros()),retained,
            double(residual/std::max(norm,std::numeric_limits<long double>::min())),double(perturbation)};
}
} // namespace hb::cpu_detail
