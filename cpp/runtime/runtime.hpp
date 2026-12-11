#pragma once

#include "runtime/transaction.hpp"

#include <complex>
#include <atomic>
#include <cstdint>
#include <memory>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <deque>
#include <unordered_map>
#include <vector>

namespace hb {

using Complex = std::complex<double>;
using Index = std::int64_t;

// Contiguous column-major storage; reshaping and selecting contiguous columns
// do not move data. No solver assumes that storage is host-addressable.
struct Array {
    std::shared_ptr<void> storage;
    std::size_t rows = 0, cols = 0, offset = 0;
    // Root allocations may leave this zero: their extent supplies the size.
    // A view records the full retained allocation, including unseen columns.
    // This trailing default keeps existing root aggregate construction valid.
    std::size_t allocation_elements = 0;
    std::size_t size() const { return rows * cols; }
    std::size_t allocation_size() const {
        return allocation_elements ? allocation_elements : offset + size();
    }
    Array view(std::size_t r, std::size_t c, std::size_t first = 0) const {
        if (first > size() || r * c > size() - first)
            throw std::invalid_argument("array view exceeds storage");
        return {storage, r, c, offset + first, allocation_size()};
    }
};

struct Indices {
    std::shared_ptr<void> storage;
    std::size_t size = 0;
};

// Host descriptions of numerical gathers are immutable and device independent.
// A Runtime owns their uploaded buffers; the description never owns a Runtime.
struct IndexPlan {
    const std::vector<Index> positions;
    const std::size_t hash;
    explicit IndexPlan(std::vector<Index> values)
        : positions(std::move(values)), hash(compute_hash(positions)) {}
private:
    static std::size_t compute_hash(const std::vector<Index>& values) {
        std::size_t result=values.size();
        for(auto i:values)result^=std::hash<Index>{}(i)+0x9e3779b9u+(result<<6)+(result>>2);
        return result;
    }
};
using IndexPlanPtr=std::shared_ptr<const IndexPlan>;

enum class Op : std::int32_t {
    constant, time, callback, add, multiply, divide, negate, power, conjugate,
    exp, sin, cos, sqrt, log, abs, select_interval
};

struct Instruction {
    Op op;
    std::int32_t a = 0, b = 0;
    double re = 0, im = 0;
};

struct Program {
    std::shared_ptr<void> storage;
    std::size_t size = 0;
};

struct SeriesTerm {
    Array matrix;
    Index coefficient;
};

struct Factorization {
    std::shared_ptr<void> storage;
    // Numerical diagnostics belong to this particular factorization and its
    // storage precision. They are never exact rank or invertibility proofs.
    std::size_t dimension = 0, bytes = 0;
    double reciprocal_condition_estimate = 0;
};

// A numerical, complete-domain sparse factorization. Its condition estimate
// is diagnostic evidence in this Runtime's precision, never an exact rank
// proof. The opaque owner retains the provider's symbolic and numeric factors.
struct SparseFactorization {
    std::shared_ptr<void> storage;
    std::size_t dimension = 0, bytes = 0;
    double reciprocal_condition_estimate = 0;
};

// Unitary Schur coordinates are numerical data, not a diagonalizability or
// exact spectral-separation proof. The same objects serve structured equations
// and matrix functions. No Runtime or preparation cache is owned here.
struct SchurDecomposition {
    Array triangular, vectors;
    std::size_t dimension = 0, bytes = 0;
    double relative_residual = 0, orthogonality_error = 0;
};

// Economy QR keeps k=min(rows,cols) columns, even for a numerically rank
// deficient matrix. A[:,column_permutation]=orthogonal*triangular; an empty
// permutation means identity. Diagnostics describe floating-point factors,
// never strict support, independence or algebraic rank.
struct QRDecomposition {
    Array orthogonal, triangular;
    std::vector<Index> column_permutation;
    std::size_t rows = 0, cols = 0, bytes = 0;
    double relative_residual = 0, orthogonality_error = 0, rounding_allowance = 0;
};

// A=left[:, :k]*diag(values)*right[:, :k]^H. Economy and full forms both keep
// every singular value. The numerical rank uses the explicitly reported
// threshold and is diagnostic only: it never removes a column or value.
struct SVDDecomposition {
    Array left, values, right;
    std::size_t rows = 0, cols = 0, bytes = 0, numerical_rank = 0;
    double rank_threshold = 0, reciprocal_condition_estimate = 0;
    double relative_residual = 0, orthogonality_error = 0, rounding_allowance = 0;
};

// Complete-domain AX+XB factorization. RHS columns are column-stacked m-by-n
// matrices. A low-rank RHS does not assert that the solution has that rank.
struct SylvesterFactorization {
    std::shared_ptr<void> storage;
    std::size_t rows = 0, cols = 0, bytes = 0;
    double reciprocal_condition_estimate = 0;
};

struct SparseArray {
    std::shared_ptr<void> storage;
    std::size_t rows, cols, entries;
    double one_norm_bound; // computed from the host coefficients at upload
};

struct Eigenbasis {
    Array values, vectors;
};

// Numerical inertia of a Hermitian matrix minus a real shift. available=false
// means that factorization, resources or validation could not establish it.
// This is selected-precision numerical evidence, never an exact sign proof.
struct HermitianInertia {
    bool available=false;
    std::size_t negative=0, factor_nonzeros=0, bytes=0;
    double relative_factor_residual=0, perturbation_bound=0;
};

enum class DecayPart { stationary, remaining, lost };

class Runtime : public std::enable_shared_from_this<Runtime> {
public:
    const bool fp32;
    const int device; // -1 for CPU
    // An opaque CPU coefficient may inspect another operator on the same runtime.
    RuntimeMutex mutex;
    // Private diagnostics for actual compact-to-complete array copies.
    // These hold no arrays and are not execution-policy inputs.
    std::atomic<std::uint64_t> coordinate_expansion_count{0};
    std::atomic<std::uint64_t> coordinate_expanded_values{0};
    std::atomic<std::uint64_t> host_download_count{0};

    Runtime(bool single, int ordinal) : fp32(single), device(ordinal) {}
    virtual ~Runtime() = default;

    virtual Array empty(std::size_t rows, std::size_t cols) = 0;
    virtual Array upload(std::size_t rows, std::size_t cols, const Complex* host) = 0;
    virtual std::vector<Complex> download(const Array& a) = 0;
    // Both runtime transactions are locked by the caller.
    virtual Array copy_from(Runtime& source, const Array& a) {
        const auto host = source.download(a);
        return upload(a.rows, a.cols, host.data());
    }
    virtual Indices indices(const std::vector<Index>& host) = 0;
    // Caller holds this Runtime's transaction. Retaining the immutable key
    // prevents address reuse; identity hits need no repeated long-vector hash.
    Indices prepared_indices(const IndexPlanPtr& plan) {
        auto found=index_cache_.find(plan.get());
        if(found!=index_cache_.end())return found->second.values;
        auto result=indices(plan->positions);
        const auto bytes=sizeof(IndexEntry)+plan->positions.capacity()*sizeof(Index)+result.size*sizeof(Index);
        constexpr std::size_t budget=16u<<20;
        if(bytes<=budget){
            while(!index_order_.empty()&&(index_cache_.size()>=256||index_bytes_+bytes>budget)){
                auto entry=index_cache_.find(index_order_.front());
                index_bytes_-=entry->second.bytes;index_cache_.erase(entry);index_order_.pop_front();
            }
            index_cache_.emplace(plan.get(),IndexEntry{plan,result,bytes});
            index_order_.push_back(plan.get());index_bytes_+=bytes;
        }
        return result;
    }
    std::size_t prepared_index_bytes() const noexcept { return index_bytes_; }
    void clear_prepared_indices() { index_cache_.clear();index_order_.clear();index_bytes_=0; }
    virtual void fill(Array& out, Complex value) = 0;
    // out = sum_j weights[j] * arrays[j], allowing an alias at the same offset.
    virtual void linear(Array& out, const std::vector<Array>& arrays,
                        const std::vector<Complex>& weights) = 0;
    // Conjugate transpose is the only transposition needed by GEMM.
    virtual void gemm(Array& out, const Array& a, const Array& b,
                      bool adjoint_a, bool adjoint_b, Complex alpha, Complex beta) = 0;
    // Numerical upper-triangular multiplication. The caller supplies exact
    // zero lower entries in a; it is not a symbolic support/rank assertion.
    virtual void upper_product(Array& out,const Array& a,const Array& b,Complex alpha,Complex beta) {
        gemm(out,a,b,false,false,alpha,beta);
    }
    // Optional small host scalar reduction of an already resident matrix.
    // Return diagonal followed by first superdiagonal only when EVERY lower
    // entry is zero. Unsupported devices decline without a host transfer.
    virtual std::optional<std::vector<Complex>> upper_triangle_band(const Array&) { return std::nullopt; }
    virtual void gemm_batch(Array& out, const Array& a, const Array& b, bool adjoint_a, bool adjoint_b,
                            Complex alpha, Complex beta, std::size_t count, std::size_t stride_out,
                            std::size_t stride_a, std::size_t stride_b) {
        for (std::size_t i = 0; i < count; ++i) {
            Array result{out.storage, out.rows, out.cols, out.offset + i * stride_out};
            Array left{a.storage, a.rows, a.cols, a.offset + i * stride_a};
            Array right{b.storage, b.rows, b.cols, b.offset + i * stride_b};
            gemm(result, left, right, adjoint_a, adjoint_b, alpha, beta);
        }
    }
    virtual void transform(Array& out, const Array& a, bool transpose, bool conjugate) = 0;
    virtual void kron(Array& out, const Array& a, const Array& b) = 0;
    // A negative gather index contributes zero; scatter indices are unique.
    // partial_sum groups indices in order [output0 terms, output1 terms, ...].
    virtual void gather(Array& out, const Array& a, const Indices& ix, bool add) = 0;
    virtual void conjugate_gather(Array& out,const Array& a,const Indices& ix) {
        auto gathered=empty(out.rows,out.cols);
        gather(gathered,a,ix,false);transform(out,gathered,false,true);
    }
    // Widen before summing in both precisions. Negative slots contribute zero.
    virtual Complex indexed_sum(const Array& a,const Indices& ix) {
        auto selected=empty(ix.size,1),ones=empty(ix.size,1);
        gather(selected,a,ix,false);fill(ones,1.);return dot(ones,selected);
    }
    // Copy a row slab across every column of disjoint arrays. Optional indices
    // permute the rows within the source slab and are shared by all columns.
    virtual void copy_rows(Array& out, std::size_t dst, const Array& in, std::size_t src,
                           std::size_t rows, const Indices& order = {}) = 0;
    virtual void scatter(Array& out, const Array& a, const Indices& ix) = 0;
    virtual void partial_sum(Array& out, const Array& a, const Indices& ix,
                             std::size_t terms) = 0;
    virtual SparseArray sparse(std::size_t rows, std::size_t cols, const std::vector<Index>& offsets,
                               const std::vector<Index>& columns, const std::vector<Complex>& values) = 0;
    virtual void spmm(Array& out, const SparseArray& a, const Array& b,
                      Complex alpha, Complex beta) = 0;
    virtual void diagonal_exp(Array& out, const Array& rates, const Array& state,
                              double duration) = 0;

    // Weight each row by its real exponential decay, using either the diagonal
    // of a square operator or the squared row norms of a column batch.
    virtual double diagonal_decay_sum(const Array& rates, const Array& state, bool trace,
                                      double duration, DecayPart part) = 0;

    virtual Complex dot(const Array& a, const Array& b) = 0; // conjugate-linear in a
    // Independent physical weights, accumulated in double before host readback.
    virtual std::vector<double> squared_norms(const std::vector<Array>& arrays) {
        std::vector<double> weights;
        weights.reserve(arrays.size());
        for (const auto& a : arrays) weights.push_back(dot(a, a).real());
        return weights;
    }
    virtual Complex trace(const Array& a) = 0;
    virtual double max_abs(const Array& a) = 0; // nonfinite values return infinity
    virtual double one_norm(const Array& a) = 0;
    virtual double error(const Array& a, const Array& b, const Array& delta,
                         double rtol, double atol) = 0; // max scaled local error
    virtual double lowest_eigenvalue(const Array& a) = 0; // Hermitian input
    // Conservative retained storage for a complete dense factor. This is an
    // admission estimate, not a peak-RSS claim about an external library.
    virtual std::size_t factor_storage_bytes(std::size_t dimension) const noexcept {
        const std::size_t item = fp32 ? 8 : 16;
        const auto limit = (std::numeric_limits<std::size_t>::max)();
        if (dimension > limit/item || (dimension && dimension > (limit/item-dimension)/dimension)) return limit;
        return dimension*dimension*item + dimension*item;
    }
    virtual Factorization factor(const Array& a) = 0;
    virtual Array solve(const Factorization& factorization, const Array& rhs) = 0;
    virtual bool supports_qr() const noexcept { return false; }
    virtual QRDecomposition qr(const Array&, bool = false) {
        throw std::runtime_error("QR decomposition is unavailable on this Runtime");
    }
    virtual bool supports_svd() const noexcept { return false; }
    virtual SVDDecomposition svd(const Array&, bool = false) {
        throw std::runtime_error("SVD decomposition is unavailable on this Runtime");
    }
    // Reusable LAPACK scratch belongs to the Runtime transaction, not to any
    // mathematical object or retained factor. Its capacity is accounted alone.
    virtual std::size_t factorization_workspace_bytes() const noexcept { return 0; }
    virtual bool supports_schur() const noexcept { return false; }
    virtual SchurDecomposition schur(const Array&) {
        throw std::runtime_error("Schur decomposition is unavailable on this Runtime");
    }
    virtual bool supports_sylvester() const noexcept { return false; }
    virtual SylvesterFactorization sylvester_factor(const Array&, const Array&) {
        throw std::runtime_error("Sylvester factorization is unavailable on this Runtime");
    }
    virtual Array sylvester_solve(const SylvesterFactorization&, const Array&) {
        throw std::runtime_error("Sylvester solve is unavailable on this Runtime");
    }
    virtual bool supports_sparse_factor() const noexcept { return false; }
    // Input is canonical host CSR, as supplied by the existing exact support
    // assembly. Providers may convert to CSC internally. A declined resource
    // estimate returns an empty handle; numerical singularity is an error.
    virtual SparseFactorization sparse_factor(std::size_t, const std::vector<Index>&,
        const std::vector<Index>&, const std::vector<Complex>&, std::size_t) {
        throw std::runtime_error("sparse direct factorization is unavailable on this Runtime");
    }
    virtual Array sparse_solve(const SparseFactorization&, const Array&) {
        throw std::runtime_error("sparse direct solve is unavailable on this Runtime");
    }
    // An empty basis means that general eigenvectors are not available from
    // this library or that the decomposition failed to converge.
    virtual bool supports_hermitian_inertia() const noexcept { return false; }
    virtual HermitianInertia hermitian_inertia(std::size_t,const std::vector<Index>&,
        const std::vector<Index>&,const std::vector<Complex>&,double,std::size_t) {
        throw std::runtime_error("Hermitian inertia is unavailable on this Runtime");
    }
    virtual std::size_t eigenbasis_limit() const noexcept { return 0; }
    virtual Eigenbasis eigenbasis(const Array&) { return {}; }
    // Complete numerical eigenpairs for the public eig/eigh operations.
    // Unlike eigenbasis(), this is not a propagation-policy shortcut. A missing
    // primitive is an explicit execution boundary, never a host fallback.
    virtual Eigenbasis complete_eigenbasis(const Array&, bool hermitian) {
        throw std::runtime_error(hermitian ? "Hermitian eigenvectors are unavailable on this Runtime"
                                          : "general eigenvectors are unavailable on this Runtime");
    }
    virtual Array absolute_column_sums(const Array& a) = 0;
    virtual double spectral_residual(const Array& residuals, const Array& eigenvalues,
                                     const Array& projected, double duration) = 0;

    virtual Program program(const std::vector<Instruction>& code) = 0;
    // Registers are complex128 even in fp32 runs: absolute time, phase, and
    // cancellation in scalar envelopes are evaluated before casting to a matrix.
    virtual void evaluate(const Program& code, double time, Array& registers) = 0;
    // A prepared diagonal can initialize phase coefficients directly from the host.
    virtual Array registers(std::size_t size, const Complex* initial = nullptr) = 0;
    virtual void series(Array& out, const std::vector<SeriesTerm>& terms,
                        const Array& registers) = 0;

    virtual void seed(std::uint64_t value) = 0;
    virtual double uniform() = 0;
    virtual void synchronize() = 0;

    Array copy(const Array& a) {
        auto out = empty(a.rows, a.cols);
        linear(out, {a}, {1});
        return out;
    }
    Array zeros(std::size_t rows, std::size_t cols) {
        auto out = empty(rows, cols);
        fill(out, 0);
        return out;
    }
private:
    struct IndexEntry { IndexPlanPtr plan;Indices values;std::size_t bytes; };
    std::unordered_map<const IndexPlan*,IndexEntry> index_cache_;
    std::deque<const IndexPlan*> index_order_;
    std::size_t index_bytes_=0;
};

std::shared_ptr<Runtime> cpu_runtime(bool fp32, std::uint64_t seed);
std::shared_ptr<Runtime> cuda_runtime(bool fp32, int device, std::uint64_t seed);

} // namespace hb
