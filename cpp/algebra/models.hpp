#pragma once

#include "algebra/placement.hpp"
#include <atomic>
#include <mutex>
#include <optional>
#include <variant>

namespace hb::structure { struct MapTensorFactor; struct BilateralView; struct SylvesterForm; struct SylvesterSplit; struct SylvesterInverseBound; }

namespace hb::algebra {

struct Dynamics;
using DynamicsPtr = std::shared_ptr<const Dynamics>;
struct Dynamics : std::enable_shared_from_this<Dynamics> {
    Space space;
    std::vector<Expr> coherent, collapse;
    std::uint64_t id;
    bool has_resident = false;
    mutable std::mutex mutex;
    mutable std::vector<std::pair<Space,DynamicsPtr>> bindings;
};
DynamicsPtr make_dynamics(Space, std::vector<Expr> coherent, std::vector<Expr> collapse);
DynamicsPtr bind_dynamics(const DynamicsPtr&, const Space&);
DynamicsPtr add_dynamics(const DynamicsPtr&, const DynamicsPtr&);
Space dynamics_space(const DynamicsPtr&);
Expr hamiltonian(const DynamicsPtr&);
bool equal_dynamics(const DynamicsPtr&, const DynamicsPtr&);
std::size_t hash_dynamics(const DynamicsPtr&);
using ChannelSelector = std::variant<std::size_t, Expr>;
std::vector<std::size_t> silent_channels(const DynamicsPtr&, const std::vector<ChannelSelector>&);

struct Instrument;
using InstrumentPtr = std::shared_ptr<const Instrument>;
struct Instrument : std::enable_shared_from_this<Instrument> {
    std::vector<std::vector<Expr>> groups;
    Space source, target;
    std::uint64_t id;
    bool has_resident = false;
    struct Binding { Space source, target; InstrumentPtr value; };
    mutable std::mutex mutex;
    mutable std::vector<Binding> bindings;
};
std::pair<Space,Space> kraus_endpoints(const std::vector<Expr>&);
Space kraus_source(const std::vector<Expr>&);
InstrumentPtr make_instrument(std::vector<std::vector<Expr>>);
InstrumentPtr bind_instrument(const InstrumentPtr&, const Space&, const Space& target = {});

// The mathematical graph owns this opaque language/execution metadata without
// knowing Python, Runtime, CUDA, or the implementation of an external backend.
struct StageMetadata { virtual ~StageMetadata() = default; };
struct EvolutionInterval;
using IntervalPtr = std::shared_ptr<const EvolutionInterval>;
struct EvolutionInterval : std::enable_shared_from_this<EvolutionInterval> {
    DynamicsPtr model;
    double start = 0, duration = 0;
    std::vector<ChannelSelector> no_jump;
    std::optional<double> rtol, atol, max_step;
    std::vector<std::pair<double,double>> segments;
    std::shared_ptr<const StageMetadata> adapter;
};
IntervalPtr make_interval(DynamicsPtr, double start, double duration,
                          std::vector<ChannelSelector>, std::optional<double> rtol,
                          std::optional<double> atol, std::optional<double> max_step,
                          std::vector<std::pair<double,double>> segments,
                          std::shared_ptr<const StageMetadata> adapter = {});

struct Map;
using MapPtr = std::shared_ptr<const Map>;
struct Map : std::enable_shared_from_this<Map> {
    std::string kind;
    std::vector<MapPtr> children;
    Space source, target;
    std::vector<Expr> amplitudes;
    InstrumentPtr instrument;
    std::size_t outcome = 0;
    IntervalPtr interval;
    std::shared_ptr<const DenseLeaf> coordinates;
    ScalarValue coefficient = 1.;
    std::shared_ptr<const StageMetadata> selection;
    Space local_source, local_target, spectator;
    std::vector<std::size_t> input_axes, output_axes;
    std::vector<std::size_t> silent;
    bool bound = false;
    std::uint64_t id = 0;
    mutable PropertyCache property_proof;
    // Exact, endpoint-scoped analysis only. The proof owns a reduced graph,
    // never this root, a numerical preparation, or a Runtime.
    mutable bool tensor_factor_checked = false;
    mutable std::shared_ptr<const structure::MapTensorFactor> tensor_factor;
    mutable bool bilateral_checked = false, sylvester_checked = false, sylvester_split_checked = false, sylvester_inverse_checked = false;
    mutable std::shared_ptr<const structure::BilateralView> bilateral;
    mutable std::shared_ptr<const structure::SylvesterForm> sylvester;
    mutable std::shared_ptr<const structure::SylvesterSplit> sylvester_split;
    mutable std::shared_ptr<const structure::SylvesterInverseBound> sylvester_inverse;
    struct Binding { Space source, target; MapPtr value; };
    mutable std::mutex mutex;
    mutable std::vector<Binding> bindings;
};
MapPtr make_map(std::string kind, std::vector<MapPtr> children = {}, Space source = {},
                Space target = {}, std::vector<Expr> amplitudes = {}, InstrumentPtr instrument = {},
                std::size_t outcome = 0, IntervalPtr interval = {},
                std::shared_ptr<const DenseLeaf> coordinates = {}, ScalarValue coefficient = 1.,
                std::shared_ptr<const StageMetadata> selection = {});
MapPtr combine_map(const std::string& kind, const MapPtr&, const MapPtr&);
MapPtr scale_map(const MapPtr&, ScalarValue);
Space map_input_space(const MapPtr&, const Space& requested = {});
Space map_source_for(const MapPtr&, const Space& target);
MapPtr bind_map(const MapPtr&, const Space& source, const Space& target = {});

} // namespace hb::algebra
