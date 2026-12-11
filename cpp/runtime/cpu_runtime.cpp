#include "csr_bound.hpp"
#include "cpu_linalg.hpp"
#include "cpu_spectral_inertia.hpp"
#include "cpu_sparse_linalg.hpp"
#include "cpu_schur.hpp"
#include "cpu_factorization.hpp"
#include "host_blas.hpp"
#include "scalar.hpp"

#include <Eigen/Core>
#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <type_traits>
#include <utility>
#include <variant>

namespace hb {
namespace {

template<class T> using Matrix = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>;

using cpu_detail::scaled;

constexpr auto infinity = std::numeric_limits<double>::infinity();

void require(bool condition, const char* message) {
    if (!condition)
        throw std::invalid_argument(message);
}

std::size_t checked_size(std::size_t rows, std::size_t cols) {
    constexpr auto limit = static_cast<std::size_t>((std::numeric_limits<Eigen::Index>::max)());
    require(rows <= limit && cols <= limit && (rows == 0 || cols <= limit / rows),
            "CPU array dimensions exceed Eigen index range");
    return rows * cols;
}

template<class T> T* offset_data(std::vector<T>& values, std::size_t offset) {
    return offset == 0 ? values.data() : values.data() + offset;
}

bool overlaps(const Array& a, const Array& b) {
    return a.storage == b.storage && a.size() && b.size() &&
           a.offset < b.offset + b.size() && b.offset < a.offset + a.size();
}

template<class Real>
class CpuRuntime final : public Runtime {
    using C = std::complex<Real>;
    struct Registers { std::vector<Complex> values; };
    using Storage = std::variant<std::vector<Real>, std::vector<C>, Registers>;
    using Input = cpu_detail::Values<Real>;
    using Csr = cpu_detail::Csr<Real>;

    struct Weighted {
        Input input;
        C weight;
    };

    std::mt19937_64 rng_;
    std::vector<Weighted> weighted_;
    std::vector<Real> scratch_real_;
    std::vector<C> scratch_complex_;
    std::vector<C> gemm_a_, gemm_b_;
    std::vector<C> diagonal_factors_;
    std::vector<double> spectral_weights_;
    Eigen::SelfAdjointEigenSolver<Matrix<Real>> eigen_real_;
    Eigen::SelfAdjointEigenSolver<Matrix<C>> eigen_complex_;
    cpu_detail::FactorizationWorkspace<Real> factorization_workspace_;

    static Storage& storage(const Array& a) {
        return *static_cast<Storage*>(a.storage.get());
    }

    static bool is_complex(const Array& a) {
        return std::holds_alternative<std::vector<C>>(storage(a));
    }

    static Input input(const Array& a) {
        if (auto* data = std::get_if<std::vector<C>>(&storage(a)))
            return {nullptr, offset_data(*data, a.offset), true};
        return {offset_data(std::get<std::vector<Real>>(storage(a)), a.offset), nullptr, false};
    }

    static double absolute_column_sum(const Input& src, std::size_t offset, std::size_t rows) {
        double sum = 0;
        for (std::size_t i = 0; i < rows; ++i)
            sum += src.abs(offset + i);
        return sum;
    }

    static Complex* register_data(const Array& a) {
        return offset_data(std::get<Registers>(storage(a)).values, a.offset);
    }

    static void promote(const Array& a) {
        if (auto* real = std::get_if<std::vector<Real>>(&storage(a))) {
            std::vector<C> complex(real->begin(), real->end());
            storage(a).template emplace<std::vector<C>>(std::move(complex));
        }
    }

    template<class T> static T* data(const Array& a) {
        return offset_data(std::get<std::vector<T>>(storage(a)), a.offset);
    }

    template<class T> T* scratch(std::size_t size) {
        auto& values = [&]() -> auto& {
            if constexpr (std::is_same_v<T, Real>) return scratch_real_;
            else return scratch_complex_;
        }();
        if (values.size() < size)
            values.resize(size);
        return values.data();
    }

    template<class T> static Eigen::Map<Matrix<T>> map(T* p, const Array& a) {
        return {p, static_cast<Eigen::Index>(a.rows), static_cast<Eigen::Index>(a.cols)};
    }

    template<class T> static Eigen::Map<const Matrix<T>> cmap(const T* p, const Array& a) {
        return {p, static_cast<Eigen::Index>(a.rows), static_cast<Eigen::Index>(a.cols)};
    }

    template<class Func> void write(Array& out, bool complex, bool temporary, Func&& func) {
        if (out.size() == 0) return;
        if (complex) promote(out);
        const auto run = [&](auto* dest) {
            auto* result = temporary ? scratch<std::remove_pointer_t<decltype(dest)>>(out.size()) : dest;
            func(result);
            if (temporary) std::copy_n(result, out.size(), dest);
        };
        if (is_complex(out)) run(data<C>(out));
        else run(data<Real>(out));
    }

    template<class T> static T narrow(Complex value) {
        if constexpr (std::is_same_v<T, Real>) return static_cast<Real>(value.real());
        else return static_cast<C>(value);
    }

    template<class T> static T conj(T value) {
        if constexpr (std::is_same_v<T, Real>) return value;
        else return std::conj(value);
    }

    template<class Entry> void combine(Array& out, std::size_t count, Entry&& entry) {
        bool complex = false;
        bool temporary = false;
        for (std::size_t j = 0; j < count; ++j) {
            const auto [array, weight] = entry(j);
            require(array.size() == out.size(), "linear combination size mismatch");
            if (weight == Complex{}) continue;
            complex = complex || weight.imag() != 0 || is_complex(array);
            temporary = temporary || (out.offset != array.offset && overlaps(out, array));
        }
        write(out, complex, temporary, [&](auto* result) {
            using T = std::remove_pointer_t<decltype(result)>;
            weighted_.clear();
            for (std::size_t j = 0; j < count; ++j) {
                const auto [array, weight] = entry(j);
                if (weight != Complex{}) weighted_.push_back({input(array), static_cast<C>(weight)});
            }
            if (weighted_.empty()) {
                std::fill_n(result, out.size(), T{});
            } else if (weighted_.size() == 1) {
                const auto& term = weighted_.front();
                if (term.weight == C{1}) {
                    for (std::size_t i = 0; i < out.size(); ++i)
                        result[i] = term.input.template get<T>(i);
                } else {
                    for (std::size_t i = 0; i < out.size(); ++i)
                        result[i] = scaled(term.weight, term.input.template get<T>(i));
                }
            } else if (weighted_.size() == 2 && weighted_[0].weight == C{1} && weighted_[1].weight == C{1}) {
                // Taylor and Krylov repeatedly accumulate a full state. Hoist
                // coefficient handling out of the element loop for this sum.
                const auto left = weighted_[0].input, right = weighted_[1].input;
                for (std::size_t i = 0; i < out.size(); ++i)
                    result[i] = left.template get<T>(i) + right.template get<T>(i);
            } else if (weighted_.size() == 3 && weighted_[0].weight == C{1} &&
                       weighted_[1].weight == C{1} && weighted_[2].weight.imag() == 0) {
                // Clenshaw adds two recurrence vectors and a real multiple
                // of the initial state, including when result aliases one input.
                const auto a = weighted_[0].input, b = weighted_[1].input, c = weighted_[2].input;
                const Real weight = weighted_[2].weight.real();
                for (std::size_t i = 0; i < out.size(); ++i)
                    result[i] = (a.template get<T>(i) + b.template get<T>(i)) + weight * c.template get<T>(i);
            } else {
                for (std::size_t i = 0; i < out.size(); ++i) {
                    T sum{};
                    for (const auto& term : weighted_)
                        sum += scaled(term.weight, term.input.template get<T>(i));
                    result[i] = sum;
                }
            }
        });
    }

    template<class T> static const T* gemm_input(const Array& a, std::vector<C>& scratch) {
        const auto src = input(a);
        if constexpr (std::is_same_v<T, Real>) {
            return src.real;
        } else {
            if (src.is_complex) return src.complex;
            if (scratch.size() < a.size()) scratch.resize(a.size());
            std::copy_n(src.real, a.size(), scratch.data());
            return scratch.data();
        }
    }

    template<class T>
    void tall_gemv(T* dest, const Array& out, const Eigen::Map<const Matrix<T>>& a,
                   const Eigen::Map<const Matrix<T>>& b, bool adjoint, bool temporary,
                   Complex alpha, Complex beta) {
        // Finish the product before adding the old output, including
        // when a view of an input aliases that output.
        auto* buffer = !temporary && beta != Complex{} ? scratch<T>(out.size()) : dest;
        auto om = map(dest, out);
        Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, 1>> product(buffer, om.rows());
        if (adjoint) {
            for (Eigen::Index j = 0; j < a.cols(); ++j)
                product(j) = a.col(j).dot(b.col(0));
        } else {
            product = a.col(0) * b(0, 0);
            for (Eigen::Index j = 1; j < a.cols(); ++j)
                product += a.col(j) * b(j, 0);
        }
        if (beta != Complex{})
            om.col(0) = narrow<T>(alpha) * product + narrow<T>(beta) * cmap(data<T>(out), out).col(0);
        else if (alpha != Complex{1})
            product *= narrow<T>(alpha);
    }

    static const std::vector<Index>& index_data(const Indices& ix) {
        return *static_cast<const std::vector<Index>*>(ix.storage.get());
    }

    static std::size_t checked_index(Index index, std::size_t size) {
        require(index >= 0 && static_cast<std::uint64_t>(index) < size, "CPU index out of bounds");
        return static_cast<std::size_t>(index);
    }

public:
    explicit CpuRuntime(std::uint64_t seed) : Runtime(std::is_same_v<Real, float>, -1), rng_(seed) {}

    Array empty(std::size_t rows, std::size_t cols) override {
        return {std::make_shared<Storage>(std::in_place_type<std::vector<Real>>,
                                          checked_size(rows, cols)), rows, cols};
    }

    Array upload(std::size_t rows, std::size_t cols, const Complex* host) override {
        const auto size = checked_size(rows, cols);
        require(size == 0 || host != nullptr, "null CPU upload data");
        if (size != 0 && std::any_of(host, host + size, [](Complex x) { return x.imag() != 0; })) {
            return {std::make_shared<Storage>(std::in_place_type<std::vector<C>>,
                                              host, host + size), rows, cols};
        }
        auto out = empty(rows, cols);
        auto* dest = data<Real>(out);
        for (std::size_t i = 0; i < size; ++i) dest[i] = static_cast<Real>(host[i].real());
        return out;
    }

    std::vector<Complex> download(const Array& a) override {
        host_download_count.fetch_add(1, std::memory_order_relaxed);
        if (a.size() == 0) return {};
        if (std::holds_alternative<Registers>(storage(a))) {
            const auto* values = register_data(a);
            return {values, values + a.size()};
        }
        const auto src = input(a);
        if (src.is_complex) return {src.complex, src.complex + a.size()};
        return {src.real, src.real + a.size()};
    }

    Indices indices(const std::vector<Index>& host) override {
        return {std::make_shared<std::vector<Index>>(host), host.size()};
    }

    void fill(Array& out, Complex value) override {
        if (out.size() == 0) return;
        if (std::holds_alternative<Registers>(storage(out))) {
            std::fill_n(register_data(out), out.size(), value);
            return;
        }
        write(out, value.imag() != 0, false, [&](auto* dest) {
            std::fill_n(dest, out.size(), narrow<std::remove_pointer_t<decltype(dest)>>(value));
        });
    }

    void linear(Array& out, const std::vector<Array>& arrays,
                const std::vector<Complex>& weights) override {
        require(arrays.size() == weights.size(), "linear combination weight count mismatch");
        combine(out, arrays.size(), [&](std::size_t i) {
            return std::pair<const Array&, Complex>(arrays[i], weights[i]);
        });
    }

    void gemm(Array& out, const Array& a, const Array& b,
              bool adjoint_a, bool adjoint_b, Complex alpha, Complex beta) override {
        const auto inner = adjoint_a ? a.rows : a.cols;
        require(out.rows == (adjoint_a ? a.cols : a.rows) &&
                out.cols == (adjoint_b ? b.rows : b.cols) &&
                inner == (adjoint_b ? b.cols : b.rows), "GEMM dimension mismatch");
        if (out.size() == 0) return;
        if (alpha == Complex{} || inner == 0) {
            if (beta == Complex{}) fill(out, 0);
            else if (beta != Complex{1}) {
                write(out, beta.imag() != 0, false, [&](auto* dest) {
                    const auto scale = narrow<std::remove_pointer_t<decltype(dest)>>(beta);
                    for (std::size_t i = 0; i < out.size(); ++i) dest[i] *= scale;
                });
            }
            return;
        }
        const bool temporary = overlaps(out, a) || overlaps(out, b);
        const bool complex = is_complex(a) || is_complex(b) || alpha.imag() != 0 || beta.imag() != 0;
        write(out, complex, temporary, [&](auto* dest) {
            using T = std::remove_pointer_t<decltype(dest)>;
            // Tiny products avoid Eigen dispatch and any real-to-complex packing.
            if (out.rows <= 4 && out.cols <= 4 && inner <= 4) {
                const auto left = input(a), right = input(b);
                const auto* previous = data<T>(out);
                const auto product_scale = static_cast<C>(alpha), previous_scale = static_cast<C>(beta);
                const bool accumulate = beta != Complex{};
                for (std::size_t j = 0; j < out.cols; ++j) {
                    for (std::size_t i = 0; i < out.rows; ++i) {
                        T sum{};
                        for (std::size_t k = 0; k < inner; ++k) {
                            const auto x = left.template get<T>(adjoint_a ? i * a.rows + k : k * a.rows + i);
                            const auto y = right.template get<T>(adjoint_b ? k * b.rows + j : j * b.rows + k);
                            sum += (adjoint_a ? conj(x) : x) * (adjoint_b ? conj(y) : y);
                        }
                        const auto index = j * out.rows + i;
                        auto value = scaled(product_scale, sum);
                        if (accumulate) value += scaled(previous_scale, previous[index]);
                        dest[index] = value;
                    }
                }
                return;
            }
            const auto am = cmap(gemm_input<T>(a, gemm_a_), a);
            const auto bm = cmap(gemm_input<T>(b, gemm_b_), b);
            // Stream a cache-resident tall basis locally when a BLAS team is
            // configured. Repeated Krylov projections otherwise wake the workers
            // for a GEMV and leave them spinning through the serial recurrence.
            if (out.cols == 1 && !adjoint_b && a.rows > a.cols &&
                a.size() <= static_cast<std::size_t>(Eigen::l2CacheSize()) / sizeof(T) &&
                host_blas::threads() > 1) {
                tall_gemv(dest, out, am, bm, adjoint_a, temporary, alpha, beta);
                return;
            }
            auto om = map(dest, out);
            const auto scale = narrow<T>(alpha);
            if (beta != Complex{}) {
                if (temporary) om = narrow<T>(beta) * cmap(data<T>(out), out);
                else if (beta != Complex{1}) om *= narrow<T>(beta);
            }
            const auto multiply = [&](const auto& left, const auto& right) {
                const std::shared_lock lock(host_blas::thread_limit);
                if (beta == Complex{}) om.noalias() = scale * (left * right);
                else om.noalias() += scale * (left * right);
            };
            if (adjoint_a && adjoint_b) multiply(am.adjoint(), bm.adjoint());
            else if (adjoint_a) multiply(am.adjoint(), bm);
            else if (adjoint_b) multiply(am, bm.adjoint());
            else multiply(am, bm);
        });
    }

    void upper_product(Array& out,const Array& a,const Array& b,Complex alpha,Complex beta) override {
        require(a.rows==a.cols&&out.rows==a.rows&&b.rows==a.cols&&out.cols==b.cols,
                "upper-triangular product dimension mismatch");
        // Eigen's scaled TriangularView product is not supported uniformly
        // by the pinned provider. Matrix functions use unit product scaling;
        // other callers retain the established general GEMM implementation.
        if(alpha!=Complex{1}){gemm(out,a,b,false,false,alpha,beta);return;}
        const bool temporary=overlaps(out,a)||overlaps(out,b);
        const bool complex=is_complex(a)||is_complex(b)||alpha.imag()!=0||beta.imag()!=0;
        write(out,complex,temporary,[&](auto* destination){
            using T=std::remove_pointer_t<decltype(destination)>;
            const auto am=cmap(gemm_input<T>(a,gemm_a_),a);
            const auto bm=cmap(gemm_input<T>(b,gemm_b_),b);
            auto result=map(destination,out);
            if(beta!=Complex{}){
                if(temporary)result=narrow<T>(beta)*cmap(data<T>(out),out);
                else if(beta!=Complex{1})result*=narrow<T>(beta);
            }
            const std::shared_lock lock(host_blas::thread_limit);
            if(beta==Complex{})result.noalias()=am.template triangularView<Eigen::Upper>()*bm;
            else result.noalias()+=am.template triangularView<Eigen::Upper>()*bm;
        });
    }

    std::optional<std::vector<Complex>> upper_triangle_band(const Array& a) override {
        require(a.rows==a.cols,"triangular band requires a square matrix");
        const auto values=input(a);const auto n=a.rows;
        for(std::size_t j=0;j<n;++j)for(std::size_t i=j+1;i<n;++i)
            if(values.template get<C>(i+j*n)!=C{})return std::nullopt;
        std::vector<Complex> band(n?n*2-1:0);
        for(std::size_t i=0;i<n;++i)band[i]=static_cast<Complex>(values.template get<C>(i+i*n));
        for(std::size_t i=0;i+1<n;++i)band[n+i]=static_cast<Complex>(values.template get<C>(i+(i+1)*n));
        return band;
    }

    void transform(Array& out, const Array& a, bool transpose, bool conjugate) override {
        require(out.rows == (transpose ? a.cols : a.rows) &&
                out.cols == (transpose ? a.rows : a.cols), "transform dimension mismatch");
        const bool temporary = overlaps(out, a) && (transpose || out.offset != a.offset);
        write(out, is_complex(a), temporary, [&](auto* dest) {
            using T = std::remove_pointer_t<decltype(dest)>;
            const auto src = input(a);
            for (std::size_t j = 0; j < a.cols; ++j) {
                for (std::size_t i = 0; i < a.rows; ++i) {
                    const auto from = j * a.rows + i;
                    const auto to = transpose ? i * out.rows + j : from;
                    const auto value = src.template get<T>(from);
                    dest[to] = conjugate ? conj(value) : value;
                }
            }
        });
    }

    void kron(Array& out, const Array& a, const Array& b) override {
        require(out.rows == checked_size(a.rows, b.rows) &&
                out.cols == checked_size(a.cols, b.cols), "Kronecker dimension mismatch");
        write(out, is_complex(a) || is_complex(b), overlaps(out, a) || overlaps(out, b),
              [&](auto* dest) {
            using T = std::remove_pointer_t<decltype(dest)>;
            const auto left = input(a), right = input(b);
            for (std::size_t j = 0; j < a.cols; ++j) {
                for (std::size_t l = 0; l < b.cols; ++l) {
                    auto* column = dest + (j * b.cols + l) * out.rows;
                    for (std::size_t i = 0; i < a.rows; ++i) {
                        const auto scale = left.template get<T>(j * a.rows + i);
                        for (std::size_t k = 0; k < b.rows; ++k)
                            column[i * b.rows + k] = scale * right.template get<T>(l * b.rows + k);
                    }
                }
            }
        });
    }

    void gather(Array& out, const Array& a, const Indices& ix, bool add) override {
        require(out.size() == ix.size, "gather index count mismatch");
        write(out, is_complex(a), overlaps(out, a), [&](auto* dest) {
            using T = std::remove_pointer_t<decltype(dest)>;
            const auto src = input(a);
            const auto& items = index_data(ix);
            const auto* previous = data<T>(out);
            for (std::size_t i = 0; i < out.size(); ++i) {
                const auto index = items[i];
                const auto value = index < 0 ? T{} : src.template get<T>(checked_index(index, a.size()));
                dest[i] = add ? previous[i] + value : value;
            }
        });
    }

    void conjugate_gather(Array& out,const Array& a,const Indices& ix) override {
        require(out.size()==ix.size,"gather index count mismatch");
        write(out,is_complex(a),overlaps(out,a),[&](auto* dest){
            using T=std::remove_pointer_t<decltype(dest)>;
            const auto src=input(a);
            const auto& items=index_data(ix);
            for(std::size_t i=0;i<out.size();++i){
                const auto index=items[i];
                dest[i]=index<0?T{}:conj(src.template get<T>(checked_index(index,a.size())));
            }
        });
    }

    Complex indexed_sum(const Array& a,const Indices& ix) override {
        const auto src=input(a);
        Complex result{};
        for(auto i:index_data(ix))if(i>=0)result+=src.template get<Complex>(checked_index(i,a.size()));
        return result;
    }

    void copy_rows(Array& out, std::size_t dst, const Array& in, std::size_t src,
                   std::size_t rows, const Indices& order) override {
        require(in.cols == out.cols && src <= in.rows && rows <= in.rows - src &&
                dst <= out.rows && rows <= out.rows - dst && (!order.size || order.size == rows) &&
                !overlaps(out, in), "invalid batched row copy");
        write(out, is_complex(in), false, [&](auto* dest) {
            using T = std::remove_pointer_t<decltype(dest)>;
            const auto source = input(in);
            const auto* indices = order.size ? index_data(order).data() : nullptr;
            for (std::size_t j = 0; j < in.cols; ++j) {
                const auto start = j * in.rows + src;
                auto* column = dest + j * out.rows + dst;
                for (std::size_t i = 0; i < rows; ++i) {
                    const auto k = indices ? checked_index(indices[i], rows) : i;
                    column[i] = source.template get<T>(start + k);
                }
            }
        });
    }

    void scatter(Array& out, const Array& a, const Indices& ix) override {
        require(a.size() == ix.size, "scatter index count mismatch");
        if (a.size() == 0) return;
        require(out.size() != 0, "scatter into empty CPU array");
        const bool temporary = overlaps(out, a);
        write(out, is_complex(a), temporary, [&](auto* dest) {
            using T = std::remove_pointer_t<decltype(dest)>;
            const auto src = input(a);
            const auto& items = index_data(ix);
            if (temporary) std::copy_n(data<T>(out), out.size(), dest);
            for (std::size_t i = 0; i < a.size(); ++i)
                dest[checked_index(items[i], out.size())] = src.template get<T>(i);
        });
    }

    void partial_sum(Array& out, const Array& a, const Indices& ix, std::size_t terms) override {
        require(ix.size == checked_size(out.size(), terms), "partial sum index count mismatch");
        if (terms == 0) {
            fill(out, 0);
            return;
        }
        write(out, is_complex(a), overlaps(out, a), [&](auto* dest) {
            using T = std::remove_pointer_t<decltype(dest)>;
            const auto src = input(a);
            const auto& items = index_data(ix);
            for (std::size_t i = 0; i < out.size(); ++i) {
                T sum{};
                for (std::size_t j = 0; j < terms; ++j) {
                    const auto index = items[i * terms + j];
                    if (index >= 0) sum += src.template get<T>(checked_index(index, a.size()));
                }
                dest[i] = sum;
            }
        });
    }

    SparseArray sparse(std::size_t rows, std::size_t cols, const std::vector<Index>& offsets,
                       const std::vector<Index>& columns, const std::vector<Complex>& values) override {
        checked_size(rows, 1);
        checked_size(cols, 1);
        checked_size(values.size(), 1);
        auto csr = std::shared_ptr<Csr>(std::make_unique<Csr>(
            cpu_detail::make_csr<Real>(rows, cols, offsets, columns, values)));
        return {std::move(csr), rows, cols, values.size(), csr_one_norm_bound(cols, columns, values, fp32)};
    }

    void spmm(Array& out, const SparseArray& a, const Array& b, Complex alpha, Complex beta) override {
        require(out.rows == a.rows && b.rows == a.cols && out.cols == b.cols, "SpMM dimension mismatch");
        require(std::get_deleter<std::default_delete<Csr>>(a.storage) != nullptr, "invalid CPU CSR storage");
        const auto& csr = *static_cast<const Csr*>(a.storage.get());
        require(a.rows == csr.offsets.size() - 1 && a.cols == csr.column_count &&
                a.entries == csr.offsets.back(), "invalid CPU CSR shape");
        if (out.size() == 0) return;

        const auto product_scale = static_cast<C>(alpha), previous_scale = static_cast<C>(beta);
        const bool accumulate = previous_scale != C{};
        if (product_scale == C{} || a.entries == 0) {
            if (!accumulate) fill(out, 0);
            else if (previous_scale != C{1}) {
                write(out, previous_scale.imag() != 0, false, [&](auto* dest) {
                    for (std::size_t i = 0; i < out.size(); ++i)
                        dest[i] = scaled(previous_scale, dest[i]);
                });
            }
            return;
        }

        const bool complex = !csr.complex.empty() || is_complex(b) ||
                             product_scale.imag() != 0 || previous_scale.imag() != 0;
        write(out, complex, overlaps(out, b), [&](auto* dest) {
            using T = std::remove_pointer_t<decltype(dest)>;
            const auto rhs = input(b);
            const auto* previous = data<T>(out);
            cpu_detail::csr_multiply(csr, rhs, b.cols, dest, previous, product_scale, previous_scale);
        });
    }

    void diagonal_exp(Array& out, const Array& rates, const Array& state, double duration) override {
        require(rates.cols == 1 && rates.rows == state.rows && out.rows == state.rows &&
                out.cols == state.cols, "diagonal exponential dimension mismatch");
        if (out.size() == 0) return;

        const bool from_registers = std::holds_alternative<Registers>(storage(rates));
        const auto* regs = from_registers ? register_data(rates) : nullptr;
        const auto src = from_registers ? Input{} : input(rates);
        if (diagonal_factors_.size() < rates.rows) diagonal_factors_.resize(rates.rows);
        bool complex = is_complex(state);
        for (std::size_t i = 0; i < rates.rows; ++i) {
            const auto rate = regs ? regs[i] : src.template get<Complex>(i);
            auto& factor = diagonal_factors_[i];
            factor = static_cast<C>(std::exp(rate * duration));
            complex = complex || factor.imag() != 0;
        }

        const bool temporary = out.offset != state.offset && overlaps(out, state);
        write(out, complex, temporary, [&](auto* dest) {
            using T = std::remove_pointer_t<decltype(dest)>;
            const auto values = input(state);
            for (std::size_t j = 0; j < state.cols; ++j) {
                const auto offset = j * state.rows;
                for (std::size_t i = 0; i < state.rows; ++i) {
                    const auto index = offset + i;
                    dest[index] = scaled(diagonal_factors_[i], values.template get<T>(index));
                }
            }
        });
    }

    double diagonal_decay_sum(const Array& rates, const Array& state, bool trace,
                              double duration, DecayPart part) override {
        require(rates.cols == 1 && rates.rows == state.rows && (!trace || state.rows == state.cols),
                "diagonal decay sum dimension mismatch");
        const auto* regs = std::holds_alternative<Registers>(storage(rates)) ? register_data(rates) : nullptr;
        const auto src = input(state), diagonal = regs ? Input{} : input(rates);
        double sum = 0;
        for (std::size_t i = 0; i < state.rows; ++i) {
            const double rate = (regs ? regs[i] : diagonal.template get<Complex>(i)).real();
            if ((rate == 0) != (part == DecayPart::stationary))
                continue;
            double population = 0;
            if (trace)
                population = src.template get<Complex>(i * (state.rows + 1)).real();
            else
                for (std::size_t col = 0; col < state.cols; ++col)
                    population += std::norm(src.template get<Complex>(i + col * state.rows));
            const double x = 2 * (rate * duration);
            const double factor = part == DecayPart::stationary ? 1 :
                                  part == DecayPart::lost ? -std::expm1(x) : std::exp(x);
            sum += population * factor;
        }
        return sum;
    }

    Complex dot(const Array& a, const Array& b) override {
        require(a.size() == b.size(), "dot product size mismatch");
        const auto left = input(a), right = input(b);
        if (!left.is_complex && !right.is_complex) {
            double sum = 0;
            for (std::size_t i = 0; i < a.size(); ++i)
                sum += static_cast<double>(left.real[i]) * right.real[i];
            return sum;
        }
        if (left.is_complex && right.is_complex && left.complex == right.complex) {
            // Norms of resident kets and Kraus branches use the same input twice.
            // Widen before squaring so rare FP32 branches retain their weight.
            double sum = 0;
            for (std::size_t i = 0; i < a.size(); ++i)
                sum += std::norm(static_cast<Complex>(left.complex[i]));
            return sum;
        }
        Complex sum{};
        for (std::size_t i = 0; i < a.size(); ++i)
            sum += std::conj(left.template get<Complex>(i)) * right.template get<Complex>(i);
        return sum;
    }

    Complex trace(const Array& a) override {
        const auto src = input(a);
        Complex sum{};
        for (std::size_t i = 0; i < (std::min)(a.rows, a.cols); ++i)
            sum += src.template get<Complex>(i * (a.rows + 1));
        return sum;
    }

    double max_abs(const Array& a) override {
        const auto src = input(a);
        double largest = 0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            const auto value = src.abs(i);
            if (!std::isfinite(value)) return infinity;
            largest = (std::max)(largest, value);
        }
        return largest;
    }

    double one_norm(const Array& a) override {
        if (a.size() == 0) return 0;
        const auto src = input(a);
        double largest = 0;
        for (std::size_t j = 0; j < a.cols; ++j) {
            const auto sum = absolute_column_sum(src, j * a.rows, a.rows);
            if (!std::isfinite(sum)) return infinity;
            largest = (std::max)(largest, sum);
        }
        return largest;
    }

    Array absolute_column_sums(const Array& a) override {
        auto out = empty(1, a.cols);
        if (a.size() == 0) return out;
        const auto src = input(a);
        auto* sums = data<Real>(out);
        for (std::size_t j = 0; j < a.cols; ++j) {
            const auto sum = absolute_column_sum(src, j * a.rows, a.rows);
            sums[j] = sum <= (std::numeric_limits<Real>::max)() ? static_cast<Real>(sum)
                                                               : std::numeric_limits<Real>::infinity();
        }
        return out;
    }

    double spectral_residual(const Array& residuals, const Array& eigenvalues,
                             const Array& projected, double duration) override {
        const auto n = projected.rows;
        require(residuals.size() == n && eigenvalues.size() == n, "spectral residual dimension mismatch");
        if (!std::isfinite(duration)) return infinity;
        if (projected.size() == 0) return 0;

        const auto errors = input(residuals), rates = input(eigenvalues), coeffs = input(projected);
        if (spectral_weights_.size() < n) spectral_weights_.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            const auto residual = errors.template get<Complex>(i), rate = rates.template get<Complex>(i);
            if (!std::isfinite(residual.real()) || residual.real() < 0 || residual.imag() != 0 ||
                !std::isfinite(rate.real()) || !std::isfinite(rate.imag())) return infinity;
            const auto x = rate.real() * duration;
            // The time-scaled form also preserves the limit for subnormal x.
            const auto integral = x == 0 ? duration :
                std::abs(x) < 1 ? duration * (std::expm1(x) / x) : std::expm1(x) / rate.real();
            spectral_weights_[i] = residual.real() * integral;
            if (!std::isfinite(spectral_weights_[i])) return infinity;
        }

        double largest = -infinity;
        for (std::size_t j = 0; j < projected.cols; ++j) {
            double sum = 0;
            for (std::size_t i = 0; i < n; ++i)
                sum += coeffs.abs(j * n + i) * spectral_weights_[i];
            if (!std::isfinite(sum)) return infinity;
            largest = (std::max)(largest, sum);
        }
        return largest;
    }

    double error(const Array& a, const Array& b, const Array& delta,
                 double rtol, double atol) override {
        require(a.size() == b.size() && a.size() == delta.size(), "local error size mismatch");
        const auto left = input(a), right = input(b), diff = input(delta);
        double largest = 0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            const auto l = left.abs(i), r = right.abs(i), d = diff.abs(i);
            if (!std::isfinite(l) || !std::isfinite(r) || !std::isfinite(d)) return infinity;
            if (d == 0) continue;
            const auto scaled = d / (atol + rtol * (std::max)(l, r));
            if (!std::isfinite(scaled)) return infinity;
            largest = (std::max)(largest, scaled);
        }
        return largest;
    }

    double lowest_eigenvalue(const Array& a) override {
        require(a.rows == a.cols && a.rows != 0, "eigenvalues require a nonempty square matrix");
        if (!std::isfinite(max_abs(a))) throw std::runtime_error("Hermitian matrix is nonfinite");
        if (a.rows == 1) return input(a).template get<Complex>(0).real();
        const auto lowest = [&](auto& eigensolver, const auto* p) -> double {
            const std::shared_lock lock(host_blas::thread_limit);
            eigensolver.compute(cmap(p, a), Eigen::EigenvaluesOnly);
            if (eigensolver.info() != Eigen::Success || !std::isfinite(eigensolver.eigenvalues()[0]))
                throw std::runtime_error("Hermitian eigensolver failed");
            return eigensolver.eigenvalues()[0];
        };
        if (is_complex(a)) return lowest(eigen_complex_, data<C>(a));
        return lowest(eigen_real_, data<Real>(a));
    }

    std::size_t factor_storage_bytes(std::size_t dimension) const noexcept override {
        const auto base = Runtime::factor_storage_bytes(dimension);
        const auto limit = (std::numeric_limits<std::size_t>::max)();
        return base > (limit-256)/2 ? limit : 2*base+256;
    }

    Factorization factor(const Array& a) override {
        require(a.rows == a.cols, "factorization requires a square matrix");
        // Factor preparation checks the actual components before safe binary
        // scaling. A finite complex value can have an overflowing modulus.
        const std::shared_lock lock(host_blas::thread_limit);
        return cpu_detail::factor_lu(input(a), a.rows);
    }

    Array solve(const Factorization& factorization, const Array& rhs) override {
        const bool complex = cpu_detail::complex_lu<Real>(factorization) || is_complex(rhs);
        auto out = empty(rhs.rows, rhs.cols);
        if (complex) promote(out);
        const std::shared_lock lock(host_blas::thread_limit);
        cpu_detail::solve_lu(factorization, input(rhs), rhs.rows, rhs.cols,
                             complex ? nullptr : data<Real>(out), complex ? data<C>(out) : nullptr);
        return out;
    }

    bool supports_qr() const noexcept override { return true; }

    QRDecomposition qr(const Array& a, bool pivoted) override {
        require(a.rows && a.cols, "QR decomposition requires a nonempty matrix");
        const auto k = std::min(a.rows, a.cols);
        QRDecomposition result;
        result.orthogonal = empty(a.rows, k);
        result.triangular = empty(k, a.cols);
        result.rows = a.rows; result.cols = a.cols;
        const bool complex = is_complex(a);
        cpu_detail::FactorizationDiagnostics diagnostics;
        if (complex) {
            promote(result.orthogonal); promote(result.triangular);
            diagnostics = cpu_detail::qr_decomposition(input(a), a.rows, a.cols,
                data<C>(result.orthogonal), data<C>(result.triangular), result.column_permutation,
                pivoted, factorization_workspace_);
        } else {
            diagnostics = cpu_detail::qr_decomposition(input(a), a.rows, a.cols,
                data<Real>(result.orthogonal), data<Real>(result.triangular), result.column_permutation,
                pivoted, factorization_workspace_);
        }
        result.bytes = sizeof(QRDecomposition) + (result.orthogonal.size()+result.triangular.size()) *
            (complex ? sizeof(C) : sizeof(Real)) + result.column_permutation.capacity()*sizeof(Index);
        result.relative_residual = diagnostics.relative_residual;
        result.orthogonality_error = diagnostics.orthogonality_error;
        result.rounding_allowance = diagnostics.rounding_allowance;
        return result;
    }

    bool supports_svd() const noexcept override { return true; }

    SVDDecomposition svd(const Array& a, bool full) override {
        require(a.rows && a.cols, "SVD decomposition requires a nonempty matrix");
        const auto k = std::min(a.rows, a.cols);
        SVDDecomposition result;
        result.left = empty(a.rows, full ? a.rows : k);
        result.values = empty(k, 1);
        result.right = empty(a.cols, full ? a.cols : k);
        result.rows = a.rows; result.cols = a.cols;
        const bool complex = is_complex(a);
        cpu_detail::FactorizationDiagnostics diagnostics;
        if (complex) {
            promote(result.left); promote(result.right);
            diagnostics = cpu_detail::svd_decomposition(input(a), a.rows, a.cols,
                data<C>(result.left), data<Real>(result.values), data<C>(result.right),
                full, factorization_workspace_);
        } else {
            diagnostics = cpu_detail::svd_decomposition(input(a), a.rows, a.cols,
                data<Real>(result.left), data<Real>(result.values), data<Real>(result.right),
                full, factorization_workspace_);
        }
        result.bytes = sizeof(SVDDecomposition) + (result.left.size()+result.right.size()) *
            (complex ? sizeof(C) : sizeof(Real)) + result.values.size()*sizeof(Real);
        result.relative_residual = diagnostics.relative_residual;
        result.orthogonality_error = diagnostics.orthogonality_error;
        result.rounding_allowance = diagnostics.rounding_allowance;
        result.numerical_rank = diagnostics.numerical_rank;
        result.rank_threshold = diagnostics.rank_threshold;
        result.reciprocal_condition_estimate = diagnostics.reciprocal_condition_estimate;
        return result;
    }

    std::size_t factorization_workspace_bytes() const noexcept override {
        return factorization_workspace_.bytes();
    }

    bool supports_schur() const noexcept override { return true; }

    SchurDecomposition schur(const Array& a) override {
        require(a.rows == a.cols && a.rows, "Schur decomposition requires a nonempty square matrix");
        Array triangular{std::make_shared<Storage>(std::in_place_type<std::vector<C>>, a.size()), a.rows, a.cols};
        Array vectors{std::make_shared<Storage>(std::in_place_type<std::vector<C>>, a.size()), a.rows, a.cols};
        const auto diagnostics = cpu_detail::schur_decomposition(input(a), a.rows, data<C>(triangular), data<C>(vectors));
        return {std::move(triangular), std::move(vectors), a.rows,
                2*a.size()*sizeof(C), diagnostics.first, diagnostics.second};
    }

    bool supports_sylvester() const noexcept override { return true; }

    SylvesterFactorization sylvester_factor(const Array& a, const Array& b) override {
        require(a.rows == a.cols && b.rows == b.cols && a.rows && b.rows,
                "Sylvester coefficients must be nonempty square matrices");
        const int power = cpu_detail::sylvester_scale(input(a), a.size(), input(b), b.size());
        Array scaled_a{std::make_shared<Storage>(std::in_place_type<std::vector<C>>, a.size()), a.rows, a.cols};
        Array scaled_b{std::make_shared<Storage>(std::in_place_type<std::vector<C>>, b.size()), b.rows, b.cols};
        cpu_detail::scaled_copy(input(a), a.size(), power, data<C>(scaled_a));
        cpu_detail::scaled_copy(input(b), b.size(), power, data<C>(scaled_b));
        const auto left = schur(scaled_a), right = schur(scaled_b);
        return cpu_detail::factor_sylvester(scaled_a, input(scaled_a), scaled_b, input(scaled_b), left, right,
            input(left.triangular), input(left.vectors), input(right.triangular), input(right.vectors), power);
    }

    Array sylvester_solve(const SylvesterFactorization& factorization, const Array& rhs) override {
        Array out{std::make_shared<Storage>(std::in_place_type<std::vector<C>>, rhs.size()), rhs.rows, rhs.cols};
        cpu_detail::solve_sylvester(factorization, input(rhs), rhs.rows, rhs.cols, data<C>(out));
        return out;
    }

    bool supports_sparse_factor() const noexcept override { return true; }

    SparseFactorization sparse_factor(std::size_t rows, const std::vector<Index>& offsets,
        const std::vector<Index>& columns, const std::vector<Complex>& values,
        std::size_t byte_budget) override {
        const std::shared_lock lock(host_blas::thread_limit);
        return cpu_detail::factor_sparse_lu<Real>(rows, offsets, columns, values, byte_budget);
    }

    Array sparse_solve(const SparseFactorization& factorization, const Array& rhs) override {
        auto out=empty(rhs.rows,rhs.cols);promote(out);
        const std::shared_lock lock(host_blas::thread_limit);
        cpu_detail::solve_sparse_lu<Real>(factorization,input(rhs),rhs.rows,rhs.cols,data<C>(out));
        return out;
    }

    bool supports_hermitian_inertia() const noexcept override { return true; }

    HermitianInertia hermitian_inertia(std::size_t rows,const std::vector<Index>& offsets,
        const std::vector<Index>& columns,const std::vector<Complex>& values,
        double shift,std::size_t byte_budget) override {
        return cpu_detail::sparse_hermitian_inertia(fp32,rows,offsets,columns,values,shift,byte_budget);
    }

    std::size_t eigenbasis_limit() const noexcept override {
        return fp32 ? 0 : 2048; // Stiff phase accumulation uses the sparse action in FP32.
    }

    Eigenbasis eigenbasis(const Array& a) override {
        if constexpr (std::is_same_v<Real, double>) {
            require(a.rows == a.cols, "eigenbasis requires a square matrix");
            if (!a.rows || a.rows > eigenbasis_limit()) return {};
            Array values{std::make_shared<Storage>(std::in_place_type<std::vector<C>>, a.rows), a.rows, 1};
            Array vectors{std::make_shared<Storage>(std::in_place_type<std::vector<C>>, a.size()), a.rows, a.cols};
            if (cpu_detail::general_eigenbasis(input(a), a.rows, data<C>(values), data<C>(vectors)))
                return {std::move(values), std::move(vectors)};
        }
        return {};
    }

    Eigenbasis complete_eigenbasis(const Array& a, bool hermitian) override {
        require(a.rows==a.cols && a.rows!=0,"eigendecomposition requires a nonempty square matrix");
        Array values{std::make_shared<Storage>(std::in_place_type<std::vector<C>>,a.rows),a.rows,1};
        Array vectors{std::make_shared<Storage>(std::in_place_type<std::vector<C>>,a.size()),a.rows,a.cols};
        const bool success=hermitian
            ?cpu_detail::hermitian_eigenbasis(input(a),a.rows,data<C>(values),data<C>(vectors))
            :cpu_detail::general_eigenbasis(input(a),a.rows,data<C>(values),data<C>(vectors));
        if(!success) throw std::runtime_error("native eigendecomposition failed to converge");
        return {std::move(values),std::move(vectors)};
    }

    Program program(const std::vector<Instruction>& code) override {
        return {std::make_shared<std::vector<Instruction>>(code), code.size()};
    }

    void evaluate(const Program& code, double time, Array& regs) override {
        require(regs.size() >= code.size, "insufficient scalar registers");
        if (code.size == 0) return;
        const auto& instructions = *static_cast<const std::vector<Instruction>*>(code.storage.get());
        evaluate_scalar(instructions.data(), code.size, time, register_data(regs));
    }

    Array registers(std::size_t size, const Complex* initial) override {
        auto values = std::vector<Complex>(checked_size(size, 1));
        if (initial)
            std::copy_n(initial, size, values.data());
        return {std::make_shared<Storage>(Registers{std::move(values)}), size, 1};
    }

    void series(Array& out, const std::vector<SeriesTerm>& terms, const Array& regs) override {
        if (terms.empty()) {
            fill(out, 0);
            return;
        }
        const auto* values = register_data(regs);
        combine(out, terms.size(), [&](std::size_t i) {
            const auto& term = terms[i];
            return std::pair<const Array&, Complex>(term.matrix, values[checked_index(term.coefficient, regs.size())]);
        });
    }

    void seed(std::uint64_t value) override { rng_.seed(value); }
    double uniform() override { return static_cast<double>(rng_() >> 11) * 0x1p-53; }
    void synchronize() override {}
};

} // namespace

std::shared_ptr<Runtime> cpu_runtime(bool fp32, std::uint64_t seed) {
    if (fp32) return std::make_shared<CpuRuntime<float>>(seed);
    return std::make_shared<CpuRuntime<double>>(seed);
}

} // namespace hb
