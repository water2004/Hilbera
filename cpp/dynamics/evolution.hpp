#pragma once

#include "lindblad.hpp"
#include "propagation/exponential.hpp"
#include "propagation/implicit.hpp"

#include <functional>

namespace hb {

struct Clock;

// Prepared generator execution. Endpoints only are cached here; operator
// groups and scalar registers belong to LindbladKernel.
class LindbladEvolution {
public:
    using Action = LindbladKernel::Action;

    LindbladEvolution(LindbladKernel generator, std::function<bool()> proof)
        : kernel(std::move(generator)), certify_dissipation(std::move(proof)) {}

    LindbladKernel kernel;
    ImplicitStatistics implicit_statistics;
    Array deterministic(const Array& state, const Clock& clock, GeneratorMode mode,
                        const std::vector<bool>& recycle);
    bool wants_propagator(const Action& action, std::size_t columns, const Clock& clock);
    Array propagator(Action& action, double duration, bool remember);
    void apply_exponential(Array& out, const Array& in, Action& action, double duration, bool remember);
    std::size_t storage_bytes() const noexcept;

private:
    std::function<bool()> certify_dissipation;
    struct Endpoint {
        GeneratorMode mode;
        double duration;
        std::vector<bool> recycle;
        Array exponential;
        std::size_t bytes;
    };
    static constexpr std::size_t endpoint_limit = 12;
    RecentDurations coherent_durations, waiting_durations;
    std::vector<Endpoint> endpoints;
    std::size_t retained_bytes = 0;

    Array constant_action(const Array& state, Action& action, const Clock& clock);
};

} // namespace hb
