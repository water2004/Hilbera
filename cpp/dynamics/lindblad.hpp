#pragma once

#include "scalar_program.hpp"
#include "operators/operator_action.hpp"

#include <limits>
#include <optional>

namespace hb {

enum class GeneratorMode { coherent, no_jump, density };

// Scalar-weighted H and the original ordered collapse groups. Owns evaluation
// scratch and coefficients, independent of the integration or sampling policy.
class LindbladKernel {
    struct Group {
        std::vector<OperatorTerm> terms;
        std::vector<SeriesTerm> dense_terms, diagonal_terms;
        bool timed = false;
        bool ready = false;
        Array matrix, loss;
        double time = std::numeric_limits<double>::quiet_NaN();

        bool dense() const { return dense_terms.size() == terms.size(); }
        bool diagonal() const { return diagonal_terms.size() == terms.size(); }
    };

    struct TermScratch {
        OperatorAction::Scratch action;
        Array raw, scaled;

        void apply(Runtime& rt, Array& out, const Array& in, const Group& group,
                   const Array& registers, bool dual = false);
    };

public:
    LindbladKernel(std::shared_ptr<Runtime> rt, std::vector<Instruction> code,
                   std::vector<std::vector<OperatorTerm>> terms, std::vector<ScalarCallback> callbacks,
                   bool verified, std::optional<OperatorAction> drift,bool dissipative_proof=false);

    Runtime& rt() const { return *runtime; }
    std::size_t dimension() const { return dim; }
    std::size_t channel_count() const { return groups.size() - 1; }
    bool empty_hamiltonian() const { return groups.front().terms.empty(); }
    bool materializes_groups() const;
    bool supports_prepared_wait() const;
    // A structural all-times H=H^H proof and explicit whole-channel losses
    // certify dissipativity on the entire Hilbert space. Pointwise numerical
    // Hamiltonian tests cannot supply the implicit solver's inverse bound.
    bool proved_dissipative_amplitude() const { return dissipative_proof && has_collapse; }
    void check_waiting_hamiltonian(double time);
    void begin_operation();
    // Retained workspaces and programs; immutable OperatorActions are owned
    // and charged by their preparing execution Kernel.
    std::size_t storage_bytes() const noexcept;
    void require_h(double time);
    const Array* stationary_rates(bool full, double time);

    class Action {
    public:
        Action(LindbladKernel& kernel, GeneratorMode mode, bool density, const std::vector<bool>& recycle)
            : mode(mode), density(density), recycle(recycle), kernel(kernel) {}

        const GeneratorMode mode;
        const bool density;
        const std::vector<bool>& recycle;

        bool recycles() const;
        bool constant() const;
        const OperatorAction* proven_drift() const;
        void operator()(Array& out, const Array& in, double time);
        void jump(Array& out, const Array& in, std::size_t channel, double time);
        void sandwich(Array& out, const Array& in, const Array& matrix);

        const Array& prepare_matrix(double time);
        void with_matrix(Array& out, const Array& in, const Array& drift);
        Array liouvillian(const Array& drift);
        double dense_bound(const Array& drift) const;

    private:
        LindbladKernel& kernel;
        Array left;
        Array loss_input, loss_output, reflected, reflected_action, contribution, channel_left;
        TermScratch scratch;
        OperatorAction::Scratch drift_scratch;

        void drift(Array& out, const Array& in, const ScalarProgram* vm);
        void channel_sandwich(Array& out, const Array& in, const Group& group, const ScalarProgram& vm);
        void with_actions(Array& out, const Array& in, const ScalarProgram* vm);
    };

private:
    std::shared_ptr<Runtime> runtime;
    std::vector<ScalarCallback> callbacks;
    std::vector<Group> groups;
    std::size_t dim = 0;
    bool timed = false, has_collapse = false, materialize = false;
    const bool verified_hamiltonian;
    const bool dissipative_proof;
    const std::optional<OperatorAction> static_drift;
    ScalarProgram coherent_vm, full_vm;
    Array coherent_g, full_g, static_g, h_diagonal, coherent_rates;
    Array materialize_basis, hermitian_work, hermitian_delta;
    Array check_basis, check_forward, check_dual, check_delta, check_ones;
    TermScratch matrix_scratch, check_scratch;
    std::vector<Indices> check_tiles;
    std::size_t check_tile_bytes=0;
    double coherent_time = std::numeric_limits<double>::quiet_NaN();
    double full_time = std::numeric_limits<double>::quiet_NaN();
    double coherent_register_time = std::numeric_limits<double>::quiet_NaN();
    double full_register_time = std::numeric_limits<double>::quiet_NaN();
    double h_checked_time = std::numeric_limits<double>::quiet_NaN();
    double h_diagonal_time = std::numeric_limits<double>::quiet_NaN();

    ScalarProgram make_program(const std::vector<Instruction>& code, std::size_t count) const;
    const OperatorAction* proven_drift(bool full) const;
    bool uses_callbacks() const;
    void ensure(Array& a);
    bool hermitian(const Array& h, double tolerance);
    bool stale(const Group& group, double time) const;
    const ScalarProgram& vm_at(bool full, double time);
    const Array& diagonal_h(const ScalarProgram& vm, double time);
    void update_group(std::size_t i, const ScalarProgram& vm, double time);
    bool check_h(const ScalarProgram& vm, double time, double tolerance);
    bool needs_h_check(double time) const;
    void require_h(const ScalarProgram& vm, double time);
    const ScalarProgram& prepare(bool full, double time);
    void prepare_recycling(const std::vector<bool>& recycle, double time);
    const Array& generator(bool full, double time);
};

} // namespace hb
