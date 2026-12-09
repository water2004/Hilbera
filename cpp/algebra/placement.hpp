#pragma once
#include "algebra/expression.hpp"
#include <optional>

namespace hb::algebra {
struct Absent : AlgebraError { using AlgebraError::AlgebraError; };
struct ContextRequired : AlgebraError { using AlgebraError::AlgebraError; };
struct Section {
    Space local, spectator;
    Space space() const { return tensor_product({local, spectator}); }
    bool operator==(const Section& other) const { return local == other.local && spectator == other.spectator; }
};
struct SectionLayout { Space support; std::vector<std::size_t> axes; Space spectator; };
struct MapOccurrence { Space target; Section source, destination; };
std::optional<Section> selected_section(const Space& local, const Space& ambient);
SectionLayout section_layout(const Space& ambient, const Section& section);
std::optional<std::pair<Section, Section>> map_sections(const Space& source, const Space& target,
                                                      const Space& ambient_source, const Space& ambient_target);
std::vector<MapOccurrence> map_occurrences(const Space& local_source, const Space& local_target,
                                         const Space& source, const Space& target = {});
MapOccurrence map_occurrence(const Space& local_source, const Space& local_target,
                             const Space& source, const Space& target = {});
Expr tensor_lift(const Expr&, const Space&, const std::vector<std::size_t>& axes);
Expr bound_binary(const std::string&, const Expr& left, const Expr& right);
bool square_only(const Expr&);
Expr contextual_binary(const std::string&, const Expr& left, const Expr& right);
Expr resolve_ambient(const Expr&);
Expr place(const Expr&, const Space& source, const Space& target = {});
Expr place_square(const Expr&, const Space& space);
std::vector<Expr> place_group(const std::vector<Expr>&, const Space& source, const Space& target = {});
Space common_space(const std::vector<Expr>&);
Expr named_binding(const Expr& original, const Expr& bound);
Expr place_amplitude(const Expr&, const Space&);
Identities operand_identities(const Expr&);
} // namespace hb::algebra
