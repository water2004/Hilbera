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
constexpr std::size_t geometry_budget=16u<<20;
bool same_coordinates(const CoordinatePtr& a, const CoordinatePtr& b) {
    return a == b || (a && b && a->hash == b->hash && a->positions == b->positions);
}
std::vector<std::vector<Index>> connected_rows(const Coordinates& coordinates,std::size_t dimension) {
    coordinates.check(checked_area(dimension,dimension),false);
    std::map<Index,Index> parents;
    auto root=[&](Index i) {
        auto found=parents.emplace(i,i).first;
        while(found->second!=i) {
            auto next=parents.find(found->second);
            found->second=next->second;i=found->second;found=parents.find(i);
        }
        return i;
    };
    for(auto p:coordinates.positions)parents[root(p%dimension)]=root(p/dimension);
    std::map<Index,std::vector<Index>> groups;
    for(const auto& pair:parents)groups[root(pair.first)].push_back(pair.first);
    std::vector<std::vector<Index>> result;
    result.reserve(groups.size());
    for(auto& pair:groups)result.push_back(std::move(pair.second));
    std::sort(result.begin(),result.end());
    return result;
}
std::size_t block_entries(const std::vector<std::vector<Index>>& rows) {
    std::size_t size=0;
    for(const auto& block:rows)size+=checked_area(block.size(),block.size());
    return size;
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
    :Coordinates(std::move(positions),{},0,0) {}
Coordinates::Coordinates(std::vector<Index> positions,std::weak_ptr<const Coordinates> transpose_origin,
                         std::size_t rows,std::size_t cols)
    : index_plan(std::make_shared<const IndexPlan>(std::move(positions))),
      positions(index_plan->positions),hash(index_plan->hash),
      canonical(std::adjacent_find(this->positions.begin(),this->positions.end(),std::greater_equal<Index>())==this->positions.end()),
      minimum(this->positions.empty()?0:*std::min_element(this->positions.begin(),this->positions.end())),
      maximum(this->positions.empty()?-1:*std::max_element(this->positions.begin(),this->positions.end())),
      bytes_(sizeof(*this)+sizeof(IndexPlan)+this->positions.capacity()*sizeof(Index)),
      transpose_origin_(std::move(transpose_origin)),transpose_rows_(rows),transpose_cols_(cols) {}
void Coordinates::check(std::size_t area,bool require_canonical) const {
    if((require_canonical&&!canonical)||minimum<0||(maximum>=0&&std::size_t(maximum)>=area))
        throw std::invalid_argument("invalid exact coordinate storage");
}
CoordinatePtr coordinate_set(std::vector<Index> positions) {
    return std::make_shared<const Coordinates>(std::move(positions));
}
CoordinateGeometry::CoordinateGeometry(const Coordinates& coordinates,std::size_t rows,std::size_t cols)
    :rows(rows),cols(cols) {
    coordinates.check(checked_area(rows,cols),false);
    std::vector<algebra::Coordinate> pairs;
    std::vector<Index> transposed,order(coordinates.positions.size()),diagonal_slots;
    pairs.reserve(order.size());transposed.reserve(order.size());
    for(std::size_t k=0;k<order.size();++k){
        auto p=coordinates.positions[k];
        pairs.emplace_back(std::size_t(p)%rows,std::size_t(p)/rows);
        transposed.push_back(p/rows+cols*(p%rows));
        if(rows==cols&&p%(rows+1)==0)diagonal_slots.push_back(k);
    }
    support=std::make_shared<const algebra::CoordinateRelation>(std::move(pairs));
    std::iota(order.begin(),order.end(),Index(0));
    std::sort(order.begin(),order.end(),[&](Index a,Index b){return transposed[a]<transposed[b];});
    std::vector<Index> canonical;canonical.reserve(order.size());
    for(auto i:order)canonical.push_back(transposed[i]);
    if(canonical!=coordinates.positions)adjoint_selection=std::make_shared<const Coordinates>(
        std::move(canonical),coordinates.weak_from_this(),cols,rows);
    adjoint_order=std::make_shared<const IndexPlan>(std::move(order));
    diagonal=std::make_shared<const IndexPlan>(std::move(diagonal_slots));
    bytes=sizeof(*this)+sizeof(algebra::CoordinateRelation)+support->entries.capacity()*sizeof(algebra::Coordinate)
        +2*sizeof(IndexPlan)+(adjoint_order->positions.capacity()+diagonal->positions.capacity())*sizeof(Index)
        +(adjoint_selection?adjoint_selection->storage_bytes():0);
}
std::shared_ptr<const CoordinateGeometry> Coordinates::geometry(std::size_t rows,std::size_t cols) const {
    std::lock_guard lock(mutex_);
    return geometry_locked(rows,cols);
}
void Coordinates::update_bytes() const {
    bytes_.store(sizeof(*this)+sizeof(IndexPlan)+positions.capacity()*sizeof(Index)+geometry_bytes_+selection_bytes_,std::memory_order_relaxed);
}
std::shared_ptr<const CoordinateGeometry> Coordinates::geometry_locked(std::size_t rows,std::size_t cols) const {
    for(const auto& entry:geometries_)if(entry->rows==rows&&entry->cols==cols)return entry;
    auto result=std::make_shared<const CoordinateGeometry>(*this,rows,cols);
    if(result->bytes<=geometry_budget){
        while(!geometries_.empty()&&(geometries_.size()>=4||geometry_bytes_+result->bytes>geometry_budget)){
            geometry_bytes_-=geometries_.front()->bytes;geometries_.erase(geometries_.begin());
        }
        geometries_.push_back(result);geometry_bytes_+=result->bytes;
        update_bytes();
    }
    return result;
}
bool Coordinates::retain_geometry_growth(const std::shared_ptr<const CoordinateGeometry>& geometry,
                                         std::size_t bytes) const {
    if(bytes>geometry_budget || geometry->bytes>geometry_budget-bytes ||
       std::find(geometries_.begin(),geometries_.end(),geometry)==geometries_.end())return false;
    while(geometry_bytes_+bytes>geometry_budget){
        auto discard=std::find_if(geometries_.begin(),geometries_.end(),[&](const auto& entry){return entry!=geometry;});
        if(discard==geometries_.end())return false;
        geometry_bytes_-=(*discard)->bytes;geometries_.erase(discard);
    }
    geometry->bytes+=bytes;geometry_bytes_+=bytes;update_bytes();return true;
}
CoordinateBlocks::CoordinateBlocks(const Coordinates& coordinates,std::size_t dimension)
    :dimension(dimension),rows(connected_rows(coordinates,dimension)),complete(block_entries(rows)==coordinates.positions.size()),
     source_(coordinates.index_plan),indices_(rows.size()),
     bytes_(sizeof(*this)+rows.capacity()*sizeof(std::vector<Index>)+indices_.capacity()*sizeof(IndexPlanPtr)) {
    for(const auto& block:rows)bytes_+=block.capacity()*sizeof(Index);
}
std::shared_ptr<const CoordinateBlocks> Coordinates::density_blocks(std::size_t dimension) const {
    std::lock_guard lock(mutex_);
    auto plan=geometry_locked(dimension,dimension);
    if(plan->blocks_)return plan->blocks_;
    auto result=std::make_shared<const CoordinateBlocks>(*this,dimension);
    if(retain_geometry_growth(plan,result->bytes_))plan->blocks_=result;
    return result;
}
IndexPlanPtr Coordinates::density_block_indices(const std::shared_ptr<const CoordinateBlocks>& blocks,
                                                std::size_t block) const {
    std::lock_guard lock(mutex_);
    if(blocks->source_!=index_plan || block>=blocks->rows.size() || !canonical)
        throw std::invalid_argument("density block does not belong to canonical coordinates");
    if(blocks->indices_[block])return blocks->indices_[block];
    auto found=std::find_if(geometries_.begin(),geometries_.end(),[&](const auto& entry){return entry->blocks_==blocks;});
    const auto dimension=blocks->dimension;
    const auto& rows=blocks->rows[block];
    std::vector<Index> slots;slots.reserve(checked_area(rows.size(),rows.size()));
    for(auto j:rows)for(auto i:rows){
        const auto position=i+dimension*j;
        auto at=std::lower_bound(positions.begin(),positions.end(),position);
        slots.push_back(at==positions.end()||*at!=position?-1:at-positions.begin());
    }
    auto result=std::make_shared<const IndexPlan>(std::move(slots));
    const auto cost=sizeof(IndexPlan)+result->positions.capacity()*sizeof(Index);
    if(found!=geometries_.end()){
        auto plan=*found;
        if(retain_geometry_growth(plan,cost)){
            blocks->indices_[block]=result;blocks->bytes_+=cost;
        }
    }
    return result;
}
CoordinatePtr Coordinates::transposed(const CoordinateGeometry& plan) const {
    if(plan.rows==transpose_rows_&&plan.cols==transpose_cols_)
        if(auto origin=transpose_origin_.lock())return origin;
    return plan.adjoint_selection?plan.adjoint_selection:shared_from_this();
}
IndexPlanPtr Coordinates::selection(const CoordinatePtr& requested) const {
    std::lock_guard lock(mutex_);
    for(const auto& entry:selections_)
        if(entry.requested==requested->index_plan || (entry.requested->hash==requested->hash&&entry.requested->positions==requested->positions))return entry.slots;
    std::vector<Index> slots;slots.reserve(requested->positions.size());
    for(auto i:requested->positions){
        auto found=std::lower_bound(positions.begin(),positions.end(),i);
        slots.push_back(found==positions.end()||*found!=i?-1:found-positions.begin());
    }
    auto result=std::make_shared<const IndexPlan>(std::move(slots));
    auto cost=sizeof(Selection)+2*sizeof(IndexPlan)+(requested->positions.capacity()+result->positions.capacity())*sizeof(Index);
    constexpr std::size_t budget=16u<<20;
    if(cost<=budget){
        while(!selections_.empty()&&(selections_.size()>=8||selection_bytes_+cost>budget)){
            selection_bytes_-=selections_.front().bytes;selections_.erase(selections_.begin());
        }
        selections_.push_back({requested->index_plan,result,cost});selection_bytes_+=cost;
        update_bytes();
    }
    return result;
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
        coordinates->check(area);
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
    return coordinates->geometry(rows,cols)->support;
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
    if (!positions->canonical) {
        std::vector<Index> sorted(source.size());
        std::vector<Index> order(source.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](Index a, Index b) { return source[a] < source[b]; });
        for (std::size_t i = 0; i < order.size(); ++i) sorted[i] = source[order[i]];
        values = runtime_ops::gather(rt, values, rt.indices(order), order.size(), 1);
        positions = coordinate_set(std::move(sorted));
    }
    positions->check(area);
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
    auto result = runtime_ops::placed(rt, {value.values}, {rt.prepared_indices(value.coordinates->index_plan)}, value.rows, value.cols);
    rt.coordinate_expansion_count.fetch_add(1, std::memory_order_relaxed);
    rt.coordinate_expanded_values.fetch_add(result.size(), std::memory_order_relaxed);
    return result;
}
Array gather(Runtime& rt, const Resident& value, const std::vector<Index>& positions,
             std::size_t rows, std::size_t cols) {
    if(checked_area(rows,cols)!=positions.size())throw std::invalid_argument("gather shape does not match indices");
    if(value.coordinates&&value.coordinates->positions==positions)return value.values.view(rows,cols);
    return gather(rt,value,coordinate_set(positions),rows,cols);
}
Array gather(Runtime& rt,const Resident& value,const CoordinatePtr& positions,std::size_t rows,std::size_t cols) {
    if (checked_area(rows,cols) != positions->positions.size()) throw std::invalid_argument("gather shape does not match indices");
    if (same_coordinates(value.coordinates,positions)) return value.values.view(rows,cols);
    const auto area = checked_area(value.rows,value.cols);
    positions->check(area,false);
    return runtime_ops::gather(rt,value.values,rt.prepared_indices(value.coordinates?value.coordinates->selection(positions):positions->index_plan),rows,cols);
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
    auto plan=value.coordinates->geometry(value.rows,value.cols);
    auto numbers=rt.empty(value.size(),1);
    rt.conjugate_gather(numbers,value.values,rt.prepared_indices(plan->adjoint_order));
    return Resident(std::move(numbers),value.coordinates->transposed(*plan),value.cols,value.rows);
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
    auto plan=value.coordinates->geometry(value.rows,value.cols);
    if(plan->diagonal->positions.empty()) return 0.;
    return rt.indexed_sum(value.values,rt.prepared_indices(plan->diagonal));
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
    // The defect is temporary. Reuse it for the corrected values once its
    // existing Hermiticity check has passed, preserving all validation.
    if(same_coordinates(value.coordinates,dual.coordinates)){
        rt.linear(defect.values,{value.values,dual.values},{.5/weight.real(),.5/weight.real()});
        return defect;
    }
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
    auto blocks=value.coordinates->density_blocks(value.rows);
    for(std::size_t k=0;k<blocks->rows.size();++k) {
        const auto& block=blocks->rows[k];
        auto matrix=blocks->complete&&blocks->rows.size()==1?value.values.view(block.size(),block.size()):
            runtime_ops::gather(rt,value.values,
                rt.prepared_indices(value.coordinates->density_block_indices(blocks,k)),block.size(),block.size());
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
