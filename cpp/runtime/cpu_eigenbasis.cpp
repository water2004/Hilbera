#include "cpu_linalg.hpp"
#include "host_blas.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace hb::cpu_detail {
namespace {
int lapack_size(std::size_t rows) {
    if (!rows || rows > std::size_t((std::numeric_limits<int>::max)()))
        throw std::invalid_argument("eigendecomposition exceeds nonempty LP64 dimensions");
    return static_cast<int>(rows);
}
int workspace_size(double value) {
    const auto rounded=std::ceil(value);
    if (!std::isfinite(rounded) || rounded<1 || rounded>(std::numeric_limits<int>::max)())
        throw std::runtime_error("LAPACK eigen workspace exceeds LP64 dimensions");
    return static_cast<int>(rounded);
}
template<class Real> bool finite(std::complex<Real> value) {
    return std::isfinite(value.real()) && std::isfinite(value.imag());
}
template<class Real>
bool general(Values<Real> input, std::size_t rows, std::complex<Real>* values,
             std::complex<Real>* vectors) {
    using C=std::complex<Real>;
    const auto n=lapack_size(rows);
    const auto size=rows*rows;
    // GEEV overwrites its input. Preserve the selected Runtime precision.
    std::vector<C> matrix(size);
    for (std::size_t i=0;i<size;++i) matrix[i]=input.template get<C>(i);
    if (!std::all_of(matrix.begin(),matrix.end(),finite<Real>)) return false;
    const char jobvl='N',jobvr='V';
    const int ldvl=1;
    C vl{},query{};
    int info=0,lwork=-1;
    std::vector<Real> rwork(2*rows);
    const std::shared_lock lock(host_blas::thread_limit);
    const auto geev=[&](C* work) {
        if constexpr(std::is_same_v<Real,double>)
            host_blas::geev(&jobvl,&jobvr,&n,matrix.data(),&n,values,&vl,&ldvl,vectors,&n,
                            work,&lwork,rwork.data(),&info);
        else
            host_blas::geev_single(&jobvl,&jobvr,&n,matrix.data(),&n,values,&vl,&ldvl,vectors,&n,
                                   work,&lwork,rwork.data(),&info);
    };
    geev(&query);
    if (info!=0) return false;
    lwork=workspace_size(query.real());
    std::vector<C> work(lwork);
    geev(work.data());
    return info==0 && std::all_of(values,values+rows,finite<Real>) &&
           std::all_of(vectors,vectors+size,finite<Real>);
}
template<class Real>
bool hermitian(Values<Real> input, std::size_t rows, std::complex<Real>* values,
               std::complex<Real>* vectors) {
    using C=std::complex<Real>;
    const auto n=lapack_size(rows);
    const auto size=rows*rows;
    for (std::size_t i=0;i<size;++i) vectors[i]=input.template get<C>(i);
    if (!std::all_of(vectors,vectors+size,finite<Real>)) return false;
    const char jobz='V',uplo='L';
    std::vector<Real> eigenvalues(rows);
    C query{};
    Real real_query=0;
    int integer_query=0,info=0,lwork=-1,lrwork=-1,liwork=-1;
    const std::shared_lock lock(host_blas::thread_limit);
    const auto heevd=[&](C* work,Real* rwork,int* iwork) {
        if constexpr(std::is_same_v<Real,double>)
            host_blas::heevd(&jobz,&uplo,&n,vectors,&n,eigenvalues.data(),work,&lwork,
                             rwork,&lrwork,iwork,&liwork,&info);
        else
            host_blas::heevd_single(&jobz,&uplo,&n,vectors,&n,eigenvalues.data(),work,&lwork,
                                    rwork,&lrwork,iwork,&liwork,&info);
    };
    heevd(&query,&real_query,&integer_query);
    if(info!=0) return false;
    lwork=workspace_size(query.real());lrwork=workspace_size(real_query);
    liwork=workspace_size(integer_query);
    std::vector<C> work(lwork);
    std::vector<Real> rwork(lrwork);
    std::vector<int> iwork(liwork);
    heevd(work.data(),rwork.data(),iwork.data());
    if(info!=0) return false;
    for(std::size_t i=0;i<rows;++i)values[i]=C(eigenvalues[i]);
    return std::all_of(values,values+rows,finite<Real>) &&
           std::all_of(vectors,vectors+size,finite<Real>);
}
}
bool general_eigenbasis(Values<double> input,std::size_t rows,Complex* values,Complex* vectors) {
    return general(input,rows,values,vectors);
}
bool general_eigenbasis(Values<float> input,std::size_t rows,std::complex<float>* values,
                       std::complex<float>* vectors) {
    return general(input,rows,values,vectors);
}
bool hermitian_eigenbasis(Values<double> input,std::size_t rows,Complex* values,Complex* vectors) {
    return hermitian(input,rows,values,vectors);
}
bool hermitian_eigenbasis(Values<float> input,std::size_t rows,std::complex<float>* values,
                         std::complex<float>* vectors) {
    return hermitian(input,rows,values,vectors);
}
} // namespace hb::cpu_detail
