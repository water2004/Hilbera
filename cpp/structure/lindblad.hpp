#pragma once

#include "structure/sparse.hpp"
#include <atomic>
#include <mutex>
#include <chrono>

namespace hb::structure {

struct TensorAction {
    std::vector<Index> axes;
    Expr expression;
};
TensorAction tensor_action(const Expr& expression);
struct TensorAnalysisCacheInfo {
    std::size_t bytes=0,entries=0,byte_limit=0,entry_limit=0;
    std::uint64_t hits=0,misses=0;
};
TensorAnalysisCacheInfo tensor_analysis_cache_info();
struct LocalTerms {
    std::vector<Index> axes;
    algebra::Space space;
    std::vector<Expr> coherent, channels;
};
std::optional<LocalTerms> local_terms(const algebra::Space& space,
                                    const std::vector<Expr>& coherent,
                                    const std::vector<Expr>& channels);
struct IndependentTerms : LocalTerms { std::vector<Index> channel_ids; };
std::vector<IndependentTerms> independent_terms(const algebra::Space& space,
                                               const std::vector<Expr>& coherent,
                                               const std::vector<Expr>& channels);

using SparseModes = std::map<Rational, SparseEntries>;
using ExactSparseModes = std::map<Rational, ExactEntries>;
using WeightedExpression = std::pair<ExactComplex, Expr>;
using ExactOperatorModes = std::map<Rational, std::vector<WeightedExpression>>;
using NumericOperatorModes = std::map<Rational,std::vector<std::pair<std::complex<double>,Expr>>>;
std::optional<std::map<Rational,Expr>> operator_fourier(const Expr& expression,
                                                       const ScalarValueResolver& resolve = {});
struct FactorModes {
    std::vector<Index> axes;
    algebra::Space space;
    SparseModes modes;
};

// Diagnostic counters do not control proof or execution policy. Timers are
// recorded at coarse native preparation boundaries, never inside arithmetic.
struct AnalysisTimer {
    std::recursive_mutex& mutex;
    std::map<std::string,std::uint64_t>& counters;
    const char* name;
    std::atomic<std::size_t>* retained_bytes = nullptr;
    std::chrono::steady_clock::time_point started=std::chrono::steady_clock::now();
    ~AnalysisTimer(){
        auto elapsed=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-started).count();
        std::lock_guard<std::recursive_mutex> lock(mutex);
        auto record=[&](std::string key,std::uint64_t value){
            auto [entry,inserted]=counters.try_emplace(std::move(key),0);
            entry->second+=value;
            if(inserted&&retained_bytes)
                retained_bytes->fetch_add(sizeof(*entry)+4*sizeof(void*)+entry->first.capacity()+1,
                                          std::memory_order_relaxed);
        };
        record(name,std::uint64_t(elapsed));
        record(std::string(name)+"_calls",1);
    }
};

// One mathematical model analysis. All methods consume already owned native
// expression nodes. Numerical objects remain lazily prepared by execution.
class LindbladAnalysis : public std::enable_shared_from_this<LindbladAnalysis> {
public:
    algebra::Space space;
    std::vector<Expr> coherent, channels;
    std::vector<OperatorTerms> groups;
    bool timed = false;
    LindbladAnalysis(algebra::Space space, std::vector<Expr> h, std::vector<Expr> l);
    std::optional<std::vector<NumericOperatorModes>> modes(const ScalarValueResolver& resolve = {}) const;
    std::optional<std::map<Rational,Expr>> drift_operators(const ScalarValueResolver& resolve = {}) const;
    std::optional<SparseEntries> constant_sparse_drift(const ScalarValueResolver& resolve = {}) const;
    std::optional<ExactOperatorModes> exact_drift_terms() const;
    std::optional<ExactSparseModes> exact_drift_modes() const;
    std::optional<std::vector<FactorModes>> factor_modes() const;
    std::optional<std::vector<SparseModes>> sparse_modes(const ScalarValueResolver& resolve = {}) const;
    double max_frequency(const ScalarValueResolver& resolve = {}) const;
    // All-time structural/numerical validation in the requested precision;
    // false asks execution to validate dynamically. This may use a tolerance
    // and therefore must not supply an exact dissipativity or inverse bound.
    bool verified_hamiltonian(double epsilon, const ScalarValueResolver& resolve = {}) const;
    // Strict, complete-domain all-time evidence, with no sampled time,
    // tolerance, user declaration or numerical property promoted to proof.
    // Unsupported symbolic factors conservatively return false.
    bool exact_hermitian_hamiltonian() const;
    std::map<std::string,std::uint64_t> diagnostics()const;
    // Owned proof containers only; shared Expression/Space graphs are not
    // charged again. Growth is accounted when preparation stores a result.
    std::size_t storage_bytes()const noexcept { return retained_bytes_.load(std::memory_order_relaxed); }
private:
    mutable std::recursive_mutex mutex_;
    mutable std::map<std::string,std::uint64_t> counters_;
    mutable bool drift_read_ = false, factors_read_ = false;
    mutable std::optional<ExactOperatorModes> drift_;
    mutable std::optional<std::vector<FactorModes>> factors_;
    mutable std::optional<bool> exact_hermitian_;
    mutable std::atomic<std::size_t> retained_bytes_{0};
    void account_drift_storage()const noexcept;
    void account_factor_storage()const noexcept;
};

std::optional<std::vector<FactorModes>> factorized_modes(const algebra::Space& space,
                                                       const ExactSparseModes& values,
                                                       const std::vector<Expr>& coherent = {});
std::optional<SparseModes> density_generator_modes(const std::vector<SparseModes>& groups,
                                                 Index dimension,
                                                 const std::optional<std::vector<Index>>& positions,
                                                 const std::vector<Index>& silent);
bool triangular_jordan_edge(const SparseEntries& entries);
std::optional<std::pair<std::vector<Index>,std::vector<Index>>> feed_forward_support(
    const SparseEntries& base, const std::vector<SparseEntries>& harmonics);

} // namespace hb::structure
