#pragma once

#include "algebra/expression.hpp"
#include "execution/coordinates.hpp"
#include "operators/operator_action.hpp"
#include "dynamics/scalar_program.hpp"

#include <list>
#include <map>
#include <unordered_map>

namespace hb::execution {

class Context;
// Direction for a numerical rounding allowance, not an interval-arithmetic
// certificate. Residual acceptance uses an upper residual and lower RHS norm.
enum class NormBound { estimate, lower, upper };
// Cached plans cannot retain the Context whose bounded cache owns them.
class ContextRef {
    std::weak_ptr<Context> owner_;
public:
    ContextRef() = default;
    ContextRef(const std::shared_ptr<Context>& owner):owner_(owner) {}
    std::shared_ptr<Context> lock() const {
        auto owner=owner_.lock();
        if(!owner) throw std::runtime_error("numerical execution context has expired");
        return owner;
    }
    std::shared_ptr<Context> operator->() const { return lock(); }
    operator std::shared_ptr<Context>() const { return lock(); }
};
struct PlanCache;
struct OperationCache;
struct MapStorage;
struct DensityPlanCache;
struct SpectralCache;
struct OuterContraction;
struct CoordinateAction {
    CoordinatePtr output;
    SparseArray matrix{};
    std::size_t rows=0,cols=0,bytes=0;
    bool available=false;
    Resident apply(Runtime& runtime,const Resident& input) const;
};
struct ResidentLeaf final : algebra::LeafData {
    std::shared_ptr<Context> context;
    Resident data;
    bool normalized, positive, single_history;
    algebra::CoordinateRelationPtr proof;
    ResidentLeaf(std::shared_ptr<Context> context, Resident data, bool normalized,
                 bool positive, bool single_history, algebra::CoordinateRelationPtr proof = {});
    algebra::CoordinateRelationPtr support() const override { return proof; }
};

struct Geometry {
    std::vector<Index> gather, restore;
    std::size_t active = 0, spectators = 0;
};
Geometry tensor_geometry(const algebra::Space& ambient, const algebra::Space& active);
std::vector<Index> combination_indices(const algebra::Space& left, const algebra::Space& right,
                                       bool direct_sum = false);
std::vector<Index> inverse_indices(const std::vector<Index>& indices);

// All numerical preparation associated with one Runtime. Mathematical DAGs
// only weakly key bounded execution caches; an unused model can be reclaimed.
class Context : public std::enable_shared_from_this<Context> {
public:
    const std::shared_ptr<Runtime> runtime;
    const std::string backend;
    std::shared_ptr<PlanCache> plans;
    std::shared_ptr<DensityPlanCache> density_plans;
    std::shared_ptr<OperationCache> operations;
    std::shared_ptr<MapStorage> map_storage;
    std::shared_ptr<SpectralCache> spectral_cache;
    explicit Context(std::shared_ptr<Runtime> runtime, std::string backend = "native");
    Resident resident(const algebra::Expr& expression);
    Array dense(const algebra::Expr& expression);
    OperatorAction action(const algebra::Expr& expression, std::size_t columns = 1);
    Complex scalar(const algebra::Expr& expression, std::optional<double> time = {});
    Resident apply_left(const algebra::Expr& expression, const Resident& value);
    Resident kraus(const std::vector<algebra::Expr>& expressions, const Resident& value);
    Resident partial_trace(const Resident& value, const algebra::Space& space,
                           const algebra::Space& kept, const algebra::Space& discarded, bool pure = false);
    algebra::Expr buffer(const Resident& data, const algebra::Space& source,
                         const algebra::Space& target, bool normalized = false,
                         bool positive = false, bool single_history = false,
                         algebra::CoordinateRelationPtr proof = {});
    // Completed structured results can realize numerical leaves while keeping
    // outer products, sums and tensor factors in their existing exact form.
    algebra::Expr transfer(const algebra::Expr& expression, bool realize_leaves = false);
    void clear();
    std::size_t cache_bytes() const;
    std::map<std::pair<std::size_t,std::size_t>,std::size_t> materializations()const;
    // Actual complete operator preparation, excluding state validation/export.
    std::map<std::pair<std::size_t,std::size_t>,std::size_t> operator_materializations()const;
    // Numerical contractions of immutable outer expressions share this
    // Context's byte pool. Entries contain arrays/scalars, never a strong
    // expression or Context owner and never new mathematical evidence.
    std::shared_ptr<const OuterContraction> outer_contraction(const algebra::Expr&);
    void remember_outer_contraction(const algebra::Expr&,std::shared_ptr<const OuterContraction>,std::size_t bytes);
private:
    struct TraceIndices { Indices values; std::size_t count=0; bool identity=false; };
    struct TraceEntry {
        algebra::Space space,kept,discarded;
        TraceIndices pure,mixed;
    };
    std::list<TraceEntry> traces_;
    std::size_t trace_bytes_=0;
    TraceIndices trace_indices(const algebra::Space& space,const algebra::Space& kept,
                               const algebra::Space& discarded,bool pure);
    struct ResidentEntry { std::weak_ptr<const algebra::Expression> owner; Resident data; std::size_t bytes; };
    struct ActionEntry { std::weak_ptr<const algebra::Expression> owner; OperatorAction action; std::size_t bytes; };
    std::unordered_map<std::uint64_t, ResidentEntry> residents_;
    std::unordered_map<std::uint64_t, ActionEntry> actions_;
    struct OuterEntry {std::weak_ptr<const algebra::Expression> owner;std::shared_ptr<const OuterContraction> value;std::size_t bytes;};
    std::unordered_map<std::uint64_t,OuterEntry> outer_contractions_;
    struct CoordinateEntry {
        std::uint64_t id;
        std::size_t hash,bytes,rows,cols;
        unsigned kind;
        CoordinatePtr input;
        std::vector<std::uint64_t> expressions;
        std::vector<std::weak_ptr<const algebra::Expression>> owners;
        std::vector<algebra::Space> spaces;
        std::shared_ptr<CoordinateAction> plan;
        std::size_t storage_bytes() const {
            return sizeof(*this)+sizeof(CoordinateAction)+plan->bytes+input->storage_bytes()
                +(plan->output&&plan->output!=input?plan->output->storage_bytes():0)
                +expressions.capacity()*sizeof(std::uint64_t)
                +owners.capacity()*sizeof(std::weak_ptr<const algebra::Expression>)
                +spaces.capacity()*sizeof(algebra::Space);
        }
    };
    std::list<CoordinateEntry> coordinate_actions_;
    std::uint64_t coordinate_serial_=0;
    // 0: resident, 1: Hilbert action, 2: compact linear action,
    // 3: numerical outer contraction. One byte pool.
    std::list<std::pair<unsigned,std::uint64_t>> order_;
    std::size_t bytes_ = 0;
    std::map<std::pair<std::size_t,std::size_t>,std::size_t> materializations_;
    std::map<std::pair<std::size_t,std::size_t>,std::size_t> operator_materializations_;
    Resident evaluate(const algebra::Expr& expression);
    OperatorAction prepare_action(const algebra::Expr& expression, std::size_t columns);
    std::shared_ptr<CoordinateAction> coordinate_action(unsigned kind,const Resident& input,
        const std::vector<algebra::Expr>& expressions,const std::vector<algebra::Space>& spaces={});
    void remember_coordinate_action(unsigned kind,const Resident& input,const std::vector<algebra::Expr>& expressions,
        const std::vector<algebra::Space>& spaces,const std::shared_ptr<CoordinateAction>& plan);
    void trim();
};

struct StorageInfo {
    std::vector<std::shared_ptr<Context>> owners;
    bool single_history = false;
};
struct StateStorageInfo {
    std::size_t nodes=0,resident_elements=0,resident_bytes=0,host_bytes=0,metadata_bytes=0,coordinate_bytes=0;
};
StateStorageInfo state_storage_info(const algebra::Expr& expression);
StorageInfo storage_info(const algebra::Expr& expression);
StorageInfo storage_info(const std::vector<algebra::Expr>& expressions);

// Acquire every known resident owner before numerical work begins. Runtime
// locks themselves detect a callback's unforeseen inverse acquisition.
class ContextTransaction {
    std::vector<std::shared_ptr<Runtime>> owners_;
    RuntimeTransaction transaction_;
    static std::vector<std::shared_ptr<Runtime>> owners(const Context&,const std::vector<algebra::Expr>&);
    static std::vector<std::shared_ptr<Runtime>> owners(const Context&,const algebra::Expr&);
    static std::vector<std::shared_ptr<Runtime>> owners(const Context&,const std::vector<algebra::Expr>&,
                                                       const std::vector<algebra::Expr>&,const algebra::Expr&);
    static std::vector<RuntimeMutex*> mutexes(const std::vector<std::shared_ptr<Runtime>>&);
public:
    explicit ContextTransaction(const Context&,const std::vector<algebra::Expr>& expressions = {});
    ContextTransaction(const Context&,const algebra::Expr& expression);
    ContextTransaction(const Context&,const std::vector<algebra::Expr>& coherent,
                       const std::vector<algebra::Expr>& channels,const algebra::Expr& state = {});
};
OperatorAction sparse_action(Runtime& runtime, std::size_t rows, std::size_t cols,
                             const std::map<algebra::Coordinate, Complex>& entries, bool drift = false);

struct CompiledScalars {
    std::vector<Instruction> instructions;
    std::vector<Index> roots;
    std::vector<ScalarCallback> callbacks;
};
CompiledScalars compile_scalars(Context& context, const std::vector<algebra::Expr>& expressions);

} // namespace hb::execution
