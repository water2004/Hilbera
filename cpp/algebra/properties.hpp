#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>

namespace hb::algebra {

// Evidence is about a mathematical property, never a tolerance for deleting
// coordinates. A declaration is deliberately weaker than numerical validation.
enum class PropertyEvidence : unsigned char { unknown, declared, validated, proved };
inline PropertyEvidence conjunction(PropertyEvidence a, PropertyEvidence b) {
    return std::min(a,b);
}
inline bool established(PropertyEvidence value) { return value>=PropertyEvidence::validated; }
struct MathematicalProperties {
    bool density=false; // Physical state role, separate from operator positivity.
    PropertyEvidence hermitian=PropertyEvidence::unknown;
    PropertyEvidence positive=PropertyEvidence::unknown;
    PropertyEvidence positive_definite=PropertyEvidence::unknown;
    PropertyEvidence isometry=PropertyEvidence::unknown;
    PropertyEvidence unitary=PropertyEvidence::unknown;
    PropertyEvidence projection=PropertyEvidence::unknown;
    PropertyEvidence normalized=PropertyEvidence::unknown;
};
struct MapProperties {
    PropertyEvidence completely_positive=PropertyEvidence::unknown;
    PropertyEvidence trace_preserving=PropertyEvidence::unknown;
    PropertyEvidence trace_nonincreasing=PropertyEvidence::unknown;
};
struct PropertyCache {
    std::atomic<std::uint32_t> bits{0};
    PropertyCache()=default;
    PropertyCache(const PropertyCache& other):bits(other.bits.load(std::memory_order_acquire)){}
    void reset(){bits.store(0,std::memory_order_release);}
};
inline MathematicalProperties merge_properties(MathematicalProperties a,const MathematicalProperties& b) {
    a.density=a.density||b.density;
    a.hermitian=std::max(a.hermitian,b.hermitian);
    a.positive=std::max(a.positive,b.positive);
    a.positive_definite=std::max(a.positive_definite,b.positive_definite);
    a.isometry=std::max(a.isometry,b.isometry);
    a.unitary=std::max(a.unitary,b.unitary);
    a.projection=std::max(a.projection,b.projection);
    a.normalized=std::max(a.normalized,b.normalized);
    return a;
}

} // namespace hb::algebra
