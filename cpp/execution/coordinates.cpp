#include "execution/coordinates.hpp"
#include "operators/density_ops.hpp"
#include "runtime/runtime_ops.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <unordered_map>

namespace hb::execution {
namespace {
std::size_t coordinate_hash(const std::vector<Index>& indices) {
    std::size_t h = indices.size();
    for (auto i : indices) h ^= std::hash<Index>{}(i) + 0x9e3779b9 + (h << 6) + (h >> 2);
    return h;
}
void check_indices(const std::vector<Index>& indices, std::size_t area) {
    if ((!indices.empty() && (indices.front() < 0 || std::size_t(indices.back()) >= area)) ||
        std::adjacent_find(indices.begin(), indices.end(), std::greater_equal<Index>()) != indices.end())
        throw std::invalid_argument("invalid exact coordinate storage");
}
std::vector<Index> selection(const Resident& data, const std::vector<Index>& requested) {
    if (!data.compact()) return requested;
    const auto& stored = data.coordinates->positions;
    std::vector<Index> result;
    result.reserve(requested.size());
    for (auto i : requested) {
        auto found = std::lower_bound(stored.begin(), stored.end(), i);
        result.push_back(found == stored.end() || *found != i ? -1 : found - stored.begin());
    }
    return result;
}
bool same_coordinates(const CoordinatePtr& a, const CoordinatePtr& b) {
    return a == b || (a && b && a->hash == b->hash && a->positions == b->positions);
}
} // namespace

std::size_t checked_area(std::size_t rows, std::size_t cols) {
    if (cols && rows > std::size_t(std::numeric_limits<Index>::max()) / cols)
        throw std::overflow_error("mathematical shape exceeds the Runtime addressable index range");
    const auto area = rows * cols;
    if (area > std::numeric_limits<std::size_t>::max() / sizeof(Complex))
        throw std::overflow_error("numerical array exceeds the addressable byte range");
    return area;
}
Coordinates::Coordinates(std::vector<Index> positions)
    : positions(std::move(positions)), hash(coordinate_hash(this->positions)) {}
CoordinatePtr coordinate_set(std::vector<Index> positions) {
    return std::make_shared<const Coordinates>(std::move(positions));
}
Resident::Resident(Array array) : values(std::move(array)), rows(values.rows), cols(values.cols) {
    checked_area(rows, cols);
}
Resident::Resident(Array array, CoordinatePtr selected, std::size_t rows, std::size_t cols)
    : values(std::move(array)), coordinates(std::move(selected)), rows(rows), cols(cols) {
    auto area = checked_area(rows, cols);
    if (coordinates) {
        if (values.size() != coordinates->positions.size() || values.cols != 1)
            throw std::invalid_argument("invalid exact coordinate storage");
        check_indices(coordinates->positions, area);
    } else if (values.size() != area)
        throw std::invalid_argument("numerical storage does not match the mathematical shape");
}
Resident::Resident(Array array, std::vector<Index> selected, std::size_t rows, std::size_t cols)
    : Resident(std::move(array), coordinate_set(std::move(selected)), rows, cols) {}
Resident Resident::view(std::size_t r, std::size_t c) const {
    if (checked_area(r,c) != checked_area(rows,cols))
        throw std::invalid_argument("coordinate view changes the full mathematical shape");
    return coordinates ? Resident(values, coordinates, r, c) : Resident(values.view(r,c));
}
algebra::CoordinateRelationPtr Resident::support() const {
    if (!coordinates) return {};
    auto proof = std::make_shared<algebra::CoordinateRelation>();
    proof->unknown = false;
    proof->entries.reserve(size());
    for (auto i : coordinates->positions) proof->entries.emplace_back(std::size_t(i) % rows, std::size_t(i) / rows);
    std::sort(proof->entries.begin(), proof->entries.end());
    return proof;
}
Resident retained(Runtime& rt, Array values, CoordinatePtr positions,
                  std::size_t rows, std::size_t cols, bool select_storage) {
    auto area = checked_area(rows, cols);
    if (!positions) {
        if (values.size() != area) throw std::invalid_argument("invalid complete numerical storage");
        return Resident(values.view(rows, cols));
    }
    if (positions->positions.size() != values.size()) throw std::invalid_argument("coordinate count differs from values");
    const auto& source = positions->positions;
    std::vector<Index> sorted = source;
    if (!std::is_sorted(sorted.begin(), sorted.end())) {
        std::vector<Index> order(source.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](Index a, Index b) { return source[a] < source[b]; });
        for (std::size_t i = 0; i < order.size(); ++i) sorted[i] = source[order[i]];
        values = runtime_ops::gather(rt, values, rt.indices(order), order.size(), 1);
        positions = coordinate_set(std::move(sorted));
    }
    check_indices(positions->positions, area);
    if (values.size() == area) return Resident(values.view(rows, cols));
    Resident value(values.view(values.size(), 1), positions, rows, cols);
    const auto item_bytes = rt.fp32 ? 8 : 16;
    if (select_storage && static_cast<long double>(value.size()) * (item_bytes + sizeof(Index)) >=
                          static_cast<long double>(area) * item_bytes)
        return Resident(materialize(rt, value));
    return value;
}
Resident retained(Runtime& rt, Array values, std::vector<Index> positions,
                  std::size_t rows, std::size_t cols, bool select_storage) {
    return retained(rt, std::move(values), coordinate_set(std::move(positions)), rows, cols, select_storage);
}
Array materialize(Runtime& rt, const Resident& value) {
    if (!value.compact()) return value.values.view(value.rows,value.cols);
    auto result = runtime_ops::placed(rt, {value.values}, {rt.indices(value.coordinates->positions)}, value.rows, value.cols);
    rt.coordinate_expansion_count.fetch_add(1, std::memory_order_relaxed);
    rt.coordinate_expanded_values.fetch_add(result.size(), std::memory_order_relaxed);
    return result;
}
Array gather(Runtime& rt, const Resident& value, const std::vector<Index>& positions,
             std::size_t rows, std::size_t cols) {
    if (checked_area(rows,cols) != positions.size()) throw std::invalid_argument("gather shape does not match indices");
    if (value.coordinates && value.coordinates->positions == positions) return value.values.view(rows,cols);
    const auto area = checked_area(value.rows,value.cols);
    for (auto i : positions) if (i < 0 || std::size_t(i) >= area) throw std::out_of_range("gather exceeds mathematical shape");
    return runtime_ops::gather(rt,value.values,rt.indices(selection(value,positions)),rows,cols);
}
Resident scaled(Runtime& rt, const Resident& value, Complex coefficient) {
    auto values = runtime_ops::combination(rt,{value.values},{coefficient});
    return Resident(std::move(values),value.coordinates,value.rows,value.cols);
}
Resident linear(Runtime& rt, const std::vector<Resident>& values, const std::vector<Complex>& coefficients) {
    if (values.empty() || values.size()!=coefficients.size()) throw std::invalid_argument("invalid linear combination");
    const auto rows=values.front().rows, cols=values.front().cols;
    bool all_compact=true, same=true;
    for (const auto& a:values) {
        if(a.rows!=rows || a.cols!=cols) throw std::invalid_argument("incompatible coordinate shapes");
        all_compact &= a.compact();
        same &= same_coordinates(a.coordinates,values.front().coordinates);
    }
    std::vector<Array> arrays;
    if(same) {
        for(const auto& a:values) arrays.push_back(a.values);
        return Resident(runtime_ops::combination(rt,arrays,coefficients),values.front().coordinates,rows,cols);
    }
    if(!all_compact) {
        for(const auto& a:values) arrays.push_back(materialize(rt,a));
        return Resident(runtime_ops::combination(rt,arrays,coefficients));
    }
    std::vector<Index> indices;
    for(const auto& a:values) indices.insert(indices.end(),a.coordinates->positions.begin(),a.coordinates->positions.end());
    std::sort(indices.begin(),indices.end());
    indices.erase(std::unique(indices.begin(),indices.end()),indices.end());
    for(const auto& a:values) arrays.push_back(gather(rt,a,indices,indices.size()));
    return retained(rt,runtime_ops::combination(rt,arrays,coefficients),std::move(indices),rows,cols);
}
Resident adjoint(Runtime& rt, const Resident& value) {
    if(!value.compact()) return Resident(runtime_ops::transform(rt,value.values,true,true));
    std::vector<Index> indices;
    indices.reserve(value.size());
    for(auto i:value.coordinates->positions) indices.push_back(i/value.rows+value.cols*(i%value.rows));
    auto numbers=runtime_ops::transform(rt,value.values,false,true);
    return retained(rt,std::move(numbers),std::move(indices),value.cols,value.rows);
}
Complex inner(Runtime& rt, const Resident& left, const Resident& right) {
    if(left.rows!=right.rows || left.cols!=right.cols) throw std::invalid_argument("inner product requires matching shapes");
    if(same_coordinates(left.coordinates,right.coordinates)) return runtime_ops::dot(rt,left.values,right.values);
    if(left.compact()) return runtime_ops::dot(rt,left.values,gather(rt,right,left.coordinates->positions,left.size()));
    if(right.compact()) return std::conj(inner(rt,right,left));
    return runtime_ops::dot(rt,left.values,right.values);
}
Complex trace(Runtime& rt, const Resident& value) {
    if(value.rows!=value.cols) throw std::invalid_argument("trace requires a square matrix");
    if(!value.compact()) return runtime_ops::trace(rt,value.values);
    std::vector<Index> entries;
    for(std::size_t i=0;i<value.size();++i) if(value.coordinates->positions[i]%(value.rows+1)==0) entries.push_back(i);
    if(entries.empty()) return 0.;
    auto selected=runtime_ops::gather(rt,value.values,rt.indices(entries),entries.size(),1);
    return rt.dot(runtime_ops::full(rt,entries.size(),1,1),selected);
}
Resident projector(Runtime& rt,const Resident& value) {
    if(value.cols!=1) throw std::invalid_argument("projector requires a column");
    if(!value.compact() || value.size()>512*1024/std::max(std::size_t{1},value.size())) {
        auto full=materialize(rt,value);
        return Resident(runtime_ops::product(rt,full,full,false,true));
    }
    std::vector<Index> positions;
    positions.reserve(value.size()*value.size());
    for(auto j:value.coordinates->positions) for(auto i:value.coordinates->positions) positions.push_back(i+value.rows*j);
    auto values=runtime_ops::product(rt,value.values,value.values,false,true);
    return retained(rt,values.view(values.size(),1),std::move(positions),value.rows,value.rows);
}
Resident normalized(Runtime& rt,const Resident& value,bool pure,double budget) {
    if(!value.compact()) return Resident(normalized_state(rt,value.values,pure,budget));
    if(pure) return Resident(normalized_state(rt,value.values,true,budget),value.coordinates,value.rows,value.cols);
    auto weight=trace(rt,value);
    const char* error="integration lost density normalization or Hermiticity; tighten solver tolerances";
    if(!std::isfinite(std::abs(weight)) || weight.real()<=0 || std::abs(weight-Complex{1})>budget) throw std::runtime_error(error);
    auto dual=adjoint(rt,value), defect=linear(rt,{value,dual},{1,-1});
    if(rt.max_abs(defect.values)>budget) throw std::runtime_error(error);
    return linear(rt,{value,dual},{.5/weight.real(),.5/weight.real()});
}
void validate(Runtime& rt,const Resident& value,bool pure,bool positivity,double tolerance) {
    if(!value.compact() || positivity) {
        validate_state(rt,materialize(rt,value),pure,positivity,tolerance); return;
    }
    if(pure) { validate_state(rt,value.values,true,false,tolerance); return; }
    auto defect=linear(rt,{value,adjoint(rt,value)},{1,-1});
    if(rt.max_abs(defect.values)>tolerance) throw std::invalid_argument("density must be Hermitian");
    auto weight=trace(rt,value);
    if(!std::isfinite(std::abs(weight)) || std::abs(weight-Complex{1})>tolerance)
        throw std::invalid_argument("density must have trace one");
}
void validate_conditioned(Runtime& rt,const Resident& value,double tolerance) {
    validate(rt,value,false,false,tolerance);
    if(!value.compact()) { validate_state(rt,value.values,false,true,tolerance); return; }
    std::map<Index,Index> parents;
    auto root=[&](Index i) {
        auto found=parents.emplace(i,i).first;
        while(found->second!=i) { i=found->second; found=parents.find(i); }
        return i;
    };
    for(auto p:value.coordinates->positions) {
        auto a=root(p%value.rows),b=root(p/value.rows);
        parents[a]=b;
    }
    std::map<Index,std::vector<Index>> blocks;
    for(const auto& p:parents) blocks[root(p.first)].push_back(p.first);
    for(const auto& pair:blocks) {
        const auto& block=pair.second;
        std::vector<Index> positions;
        for(auto j:block) for(auto i:block) positions.push_back(i+value.rows*j);
        auto matrix=gather(rt,value,positions,block.size(),block.size());
        double minimum;
        if(block.size()==1) minimum=rt.trace(matrix).real();
        else {
            auto dual=runtime_ops::transform(rt,matrix,true,true);
            auto hermitian=runtime_ops::combination(rt,{matrix,dual},{.5,.5});
            minimum=rt.lowest_eigenvalue(hermitian);
        }
        if(!(minimum>=-tolerance)) throw std::invalid_argument("conditional density must be positive semidefinite");
    }
}
Resident imported(Runtime& target,Runtime& source,const Resident& value) {
    if(&target==&source || (target.device<0 && source.device<0 && target.fp32==source.fp32)) return value;
    return Resident(target.copy_from(source,value.values),value.coordinates,value.rows,value.cols);
}
} // namespace hb::execution
