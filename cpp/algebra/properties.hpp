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

// A metadata-only refinement does not change endpoints, coefficients or
// children. Its cached conclusions can therefore be joined with the added
// evidence instead of traversing and proving the immutable DAG again.
inline MathematicalProperties property_implications(MathematicalProperties p) {
    p.positive=std::max(p.positive,p.positive_definite);
    p.positive=std::max(p.positive,p.projection);
    p.hermitian=std::max(p.hermitian,p.positive);
    p.isometry=std::max(p.isometry,p.unitary);
    return p;
}
inline std::uint32_t property_bits(const MathematicalProperties& p) {
    return (1u<<31) | unsigned(p.density) | (unsigned(p.hermitian)<<1)
        | (unsigned(p.positive)<<3) | (unsigned(p.positive_definite)<<5)
        | (unsigned(p.isometry)<<7) | (unsigned(p.unitary)<<9)
        | (unsigned(p.projection)<<11) | (unsigned(p.normalized)<<13);
}
inline MathematicalProperties properties_from_bits(std::uint32_t bits) {
    return {bool(bits&1),PropertyEvidence((bits>>1)&3),PropertyEvidence((bits>>3)&3),
        PropertyEvidence((bits>>5)&3),PropertyEvidence((bits>>7)&3),
        PropertyEvidence((bits>>9)&3),PropertyEvidence((bits>>11)&3),
        PropertyEvidence((bits>>13)&3)};
}

} // namespace hb::algebra
