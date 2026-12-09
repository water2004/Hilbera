#include "execution/density_coordinates.hpp"
#include "runtime/runtime_ops.hpp"
#include <algorithm>
#include <map>
#include <deque>
#include <numeric>
#include <set>

namespace hb::execution {
namespace {
constexpr std::size_t index_cache_bytes=16u<<20;
std::size_t index_bytes(const Indices& values){return values.size*sizeof(Index);}
std::vector<Index> all_indices(std::size_t count){std::vector<Index>values(count);std::iota(values.begin(),values.end(),Index(0));return values;}
algebra::Space active_space(const algebra::Space&space,const std::vector<std::size_t>&axes){auto leaves=algebra::factors(space);std::vector<algebra::Space>parts;std::set<std::size_t>seen;for(auto axis:axes){if(axis>=leaves.size()||!seen.insert(axis).second)throw std::invalid_argument("invalid tensor axis selection");parts.push_back(leaves[axis]);}return algebra::tensor_product(parts);}
}
DensityCoordinates::DensityCoordinates(algebra::Space system,CoordinatePtr positions)
 :space(std::move(system)),selection(std::move(positions)),dimension(space.numeric_dim()),
  size(selection?selection->positions.size():checked_area(dimension,dimension)),
  hash(space.hash()^(selection?selection->hash:0x51d7e8a3u)){
    auto area=checked_area(dimension,dimension);if(selection){auto copy=selection->positions;std::sort(copy.begin(),copy.end());if((!copy.empty()&&(copy.front()<0||std::size_t(copy.back())>=area))||std::adjacent_find(copy.begin(),copy.end())!=copy.end())throw std::invalid_argument("density coordinates must be distinct indices in End(H)");}
}
std::vector<Index> DensityCoordinates::positions()const{return selection?selection->positions:all_indices(size);}
algebra::CoordinateRelationPtr DensityCoordinates::support()const{
    if(!selection)return structure::unknown_relation();std::lock_guard lock(mutex_);if(!support_){std::vector<algebra::Coordinate>entries;entries.reserve(size);for(auto p:selection->positions)entries.emplace_back(std::size_t(p)%dimension,std::size_t(p)/dimension);support_=structure::finite_relation(std::move(entries));}return support_;
}
bool DensityCoordinates::operator==(const DensityCoordinates&other)const{return space==other.space&&bool(selection)==bool(other.selection)&&(!selection||selection->positions==other.selection->positions);}
std::optional<std::vector<std::vector<Index>>> DensityCoordinates::blocks()const{
    std::lock_guard lock(mutex_);if(blocks_read_)return blocks_;blocks_read_=true;if(!selection){blocks_=std::vector<std::vector<Index>>{all_indices(dimension)};return blocks_;}
    std::vector<std::vector<std::size_t>>edges;for(auto p:selection->positions)edges.push_back({std::size_t(p)%dimension,std::size_t(p)/dimension});auto groups=structure::support_components(edges);std::size_t count=0;std::vector<std::vector<Index>>result;for(auto&group:groups){count+=group.size()*group.size();result.emplace_back(group.begin(),group.end());}if(count==size)blocks_=std::move(result);return blocks_;
}
std::vector<Index> repeat_indices(const std::vector<Index>&indices,std::size_t dimension,std::size_t columns){checked_area(dimension,columns);std::vector<Index>result;result.reserve(checked_area(indices.size(),columns));for(std::size_t col=0;col<columns;++col)for(auto index:indices)result.push_back(Index(col*dimension)+index);return result;}
Indices DensityCoordinates::indices(const std::shared_ptr<Runtime>&runtime,std::size_t columns)const{
    std::lock_guard lock(mutex_);
    indices_.erase(std::remove_if(indices_.begin(),indices_.end(),[](const IndexCache&entry){return entry.runtime.expired();}),indices_.end());
    for(const auto&entry:indices_)if(entry.columns==columns&&entry.runtime.lock()==runtime)return entry.values;
    auto result=runtime->indices(repeat_indices(positions(),checked_area(dimension,dimension),columns));
    const auto cost=index_bytes(result);
    if(cost<=index_cache_bytes){
        std::size_t retained=0;for(const auto&entry:indices_)retained+=index_bytes(entry.values);
        while(!indices_.empty()&&(indices_.size()>=8||retained+cost>index_cache_bytes)){
            retained-=index_bytes(indices_.front().values);indices_.erase(indices_.begin());
        }
        indices_.push_back({runtime,columns,result});
    }
    return result;
}
std::size_t DensityCoordinates::storage_bytes()const{
    std::lock_guard lock(mutex_);
    std::size_t bytes=sizeof(*this)+(selection?selection->positions.capacity()*sizeof(Index):0);
    if(support_)bytes+=support_->entries.capacity()*sizeof(algebra::Coordinate);
    if(blocks_)for(const auto&block:*blocks_)bytes+=sizeof(block)+block.capacity()*sizeof(Index);
    for(const auto&entry:indices_)bytes+=sizeof(entry)+index_bytes(entry.values);
    return bytes;
}
Array DensityCoordinates::pack(Runtime&rt,const Resident&data,bool check)const{
    auto area=checked_area(dimension,dimension);if(data.rows*data.cols!=area)throw std::invalid_argument("density input shape mismatch");if(!selection)return materialize(rt,data).view(area,1);
    if(data.compact()){
        if(check){auto sorted=selection->positions;std::sort(sorted.begin(),sorted.end());if(!std::includes(sorted.begin(),sorted.end(),data.coordinates->positions.begin(),data.coordinates->positions.end()))throw std::invalid_argument("coordinate storage extends outside the proved support");}
        return gather(rt,data,selection->positions,size,1);
    }
    auto values=data.values.view(area,1);auto ix=indices(rt.shared_from_this());auto result=runtime_ops::gather(rt,values,ix,size,1);
    if(check){auto restored=runtime_ops::placed(rt,{result},{ix},area,1);if(rt.max_abs(runtime_ops::combination(rt,{values,restored},{1.,-1.}))!=0)throw std::invalid_argument("operator has nonzero entries outside the proved support");}return result;
}
Array DensityCoordinates::pack_columns(Runtime&rt,const Array&data)const{if(!selection)return data;return runtime_ops::gather(rt,data,indices(rt.shared_from_this(),data.cols),size,data.cols);}
Array DensityCoordinates::unpack(Runtime&rt,const Array&data)const{if(!selection)return data.cols==1?data.view(dimension,dimension):data;auto result=runtime_ops::placed(rt,{data},{indices(rt.shared_from_this(),data.cols)},checked_area(dimension,dimension),data.cols);return data.cols==1?result.view(dimension,dimension):result;}
DensityCoordinatesPtr density_coordinates(const algebra::Space&space,CoordinatePtr positions){return std::make_shared<const DensityCoordinates>(space,std::move(positions));}
DensityCoordinatesPtr effective_density_coordinates(const algebra::Space&space,const std::vector<algebra::Expr>&h,const std::vector<algebra::Expr>&l,const algebra::CoordinateRelationPtr&input,const std::vector<Index>&silent){
    if(!input||input->unknown)return density_coordinates(space);
    struct Entry {
        algebra::Space space;
        std::vector<std::uint64_t> h,l;
        std::vector<std::weak_ptr<const algebra::Expression>> owners;
        algebra::CoordinateRelationPtr input;
        std::size_t input_hash;
        std::vector<Index> silent;
        // A mathematical closure cache owns only host coordinates. Runtime
        // index buffers live with an execution plan, never this global cache.
        CoordinatePtr selection;
        std::weak_ptr<const DensityCoordinates> result;
        std::size_t bytes;
    };
    static std::deque<Entry> cache;
    static std::mutex mutex;
    static std::size_t bytes=0;
    std::vector<std::uint64_t> hi,li;
    std::vector<std::weak_ptr<const algebra::Expression>> owners;
    for(const auto&e:h){hi.push_back(e->id);owners.emplace_back(e);}
    for(const auto&e:l){li.push_back(e->id);owners.emplace_back(e);}
    auto hash=input->hash();
    {
        std::lock_guard lock(mutex);
        for(auto it=cache.begin();it!=cache.end();) {
            bool expired=false;for(const auto& owner:it->owners)expired=expired||owner.expired();
            if(expired){bytes-=it->bytes;it=cache.erase(it);continue;}
            if(it->input_hash==hash&&it->h==hi&&it->l==li&&it->silent==silent&&it->space==space&&*it->input==*input){
                if(auto result=it->result.lock())return result;
                auto result=density_coordinates(space,it->selection);it->result=result;return result;
            }
            ++it;
        }
    }
    auto relations=structure::generator_relations(h,l);
    auto reached=structure::density_closure(relations,input,space.numeric_dim(),std::vector<std::size_t>(silent.begin(),silent.end()));
    DensityCoordinatesPtr result;
    if(reached->unknown)result=density_coordinates(space);
    else{
        std::vector<Index>positions;positions.reserve(reached->entries.size());
        for(const auto&[i,j]:reached->entries)positions.push_back(i+space.numeric_dim()*j);
        std::sort(positions.begin(),positions.end());
        result=density_coordinates(space,coordinate_set(std::move(positions)));
    }
    auto retained=256+owners.size()*32+input->entries.size()*sizeof(algebra::Coordinate)+(result->restricted()?result->size*sizeof(Index):0);
    if(retained<=16u*1024*1024){
        std::lock_guard lock(mutex);
        while(!cache.empty()&&(cache.size()>=128||bytes+retained>16u*1024*1024)){bytes-=cache.front().bytes;cache.pop_front();}
        cache.push_back({space,std::move(hi),std::move(li),std::move(owners),input,hash,silent,result->selection,result,retained});bytes+=retained;
    }
    return result;
}

std::vector<Index> permuted_indices(const std::vector<std::size_t>&dimensions,const std::vector<std::size_t>&order){std::vector<std::size_t>strides(dimensions.size());std::size_t size=1;for(std::size_t i=dimensions.size();i;--i){strides[i-1]=size;size=checked_area(size,dimensions[i-1]);}std::vector<Index>result{0};std::set<std::size_t>seen;for(auto axis:order){if(axis>=dimensions.size()||!seen.insert(axis).second)throw std::invalid_argument("invalid tensor axis order");std::vector<Index>next;next.reserve(checked_area(result.size(),dimensions[axis]));for(auto offset:result)for(std::size_t i=0;i<dimensions[axis];++i)next.push_back(offset+i*strides[axis]);result=std::move(next);}return result;}
DensityPermutation density_permutation(const algebra::Space&space,const std::vector<std::size_t>&axes,std::size_t columns){
    auto geometry=tensor_geometry(space,active_space(space,axes));std::size_t d=space.numeric_dim(),a=geometry.active,r=geometry.spectators;DensityPermutation result;result.active=a;result.spectators=r;std::vector<Index>one;one.reserve(checked_area(d,d));for(std::size_t y=0;y<r;++y)for(std::size_t x=0;x<r;++x)for(std::size_t j=0;j<a;++j)for(std::size_t i=0;i<a;++i)one.push_back(geometry.gather[i+a*x]+d*geometry.gather[j+a*y]);result.gather=repeat_indices(one,checked_area(d,d),columns);result.restore=inverse_indices(result.gather);return result;
}
Array grouped_density(const std::shared_ptr<Runtime>&rt,const Array&value,const algebra::Space&space,const std::vector<std::size_t>&axes){auto p=density_permutation(space,axes,value.cols);return runtime_ops::gather(*rt,value,rt->indices(p.gather),checked_area(p.active,p.active),checked_area(p.spectators,p.spectators)*value.cols);}
Array ungrouped_density(const std::shared_ptr<Runtime>&rt,const Array&value,const algebra::Space&space,const std::vector<std::size_t>&axes,std::size_t columns){auto p=density_permutation(space,axes,columns);return runtime_ops::gather(*rt,value,rt->indices(p.restore),checked_area(space.numeric_dim(),space.numeric_dim()),columns);}
std::vector<Index> grouped_projector_indices(const algebra::Space&space,const std::vector<std::size_t>&axes){auto geometry=tensor_geometry(space,active_space(space,axes));std::vector<Index>result;auto d=space.numeric_dim();result.reserve(checked_area(d,d));for(auto j:geometry.restore)for(auto i:geometry.restore)result.push_back(i+d*j);return result;}
RestrictedDensityBatch::RestrictedDensityBatch(DensityCoordinatesPtr source,DensityCoordinatesPtr active,std::vector<Index>indices,std::size_t count)
 :layout(std::move(source)),local(std::move(active)),slots(std::move(indices)),columns(count),size(checked_area(local->size,columns)),complete(size==layout->size),identity(complete){for(std::size_t i=0;i<slots.size();++i)identity=identity&&slots[i]==Index(i);}
std::shared_ptr<RestrictedDensityBatch> RestrictedDensityBatch::analyze(DensityCoordinatesPtr layout,const std::vector<std::size_t>&axes,const algebra::Space&active){
    if(!layout->restricted()||!layout->size||layout->size>structure::coordinate_capacity/4)return {};
    auto leaves=algebra::factors(layout->space);std::vector<std::size_t>dims,strides(leaves.size()),rest;std::size_t stride=1;for(const auto&leaf:leaves)dims.push_back(leaf.numeric_dim());for(std::size_t i=dims.size();i;--i){strides[i-1]=stride;stride*=dims[i-1];}std::size_t spectators=1;for(std::size_t i=0;i<dims.size();++i)if(std::find(axes.begin(),axes.end(),i)==axes.end()){rest.push_back(i);spectators*=dims[i];}
    std::map<Index,std::pair<Index,Index>>cache;auto split=[&](Index value){auto known=cache.find(value);if(known!=cache.end())return known->second;Index local=0,other=0;for(auto axis:axes)local=local*dims[axis]+(value/strides[axis])%dims[axis];for(auto axis:rest)other=other*dims[axis]+(value/strides[axis])%dims[axis];return cache.emplace(value,std::make_pair(local,other)).first->second;};
    std::vector<std::pair<Index,Index>>pairs;std::map<Index,std::set<Index>>slices;std::set<Index>positions;
    for(auto position:layout->selection->positions){auto[i,x]=split(position%layout->dimension);auto[j,y]=split(position/layout->dimension);Index local=i+active.numeric_dim()*j,other=x+spectators*y;pairs.emplace_back(local,other);slices[other].insert(local);positions.insert(local);}
    auto local=density_coordinates(active,positions.size()==checked_area(active.numeric_dim(),active.numeric_dim())?CoordinatePtr{}:coordinate_set({positions.begin(),positions.end()}));
    std::map<Index,Index>index,columns;Index count=0;for(auto i:positions)index[i]=count++;count=0;for(const auto&[other,rows]:slices)columns[other]=count++;
    std::vector<Index>slots;for(const auto&[i,j]:pairs)slots.push_back(index[i]+local->size*columns[j]);auto result=std::make_shared<RestrictedDensityBatch>(layout,local,std::move(slots),columns.size());std::set<std::vector<Index>>patterns;for(const auto&[other,rows]:slices)patterns.emplace(rows.begin(),rows.end());result->patterns.assign(patterns.begin(),patterns.end());return result;
}
RestrictedDensityBatch::IndexCache RestrictedDensityBatch::indices(const std::shared_ptr<Runtime>&rt,std::size_t count)const{
    std::lock_guard lock(mutex_);
    indices_.erase(std::remove_if(indices_.begin(),indices_.end(),[](const IndexCache&entry){return entry.runtime.expired();}),indices_.end());
    for(const auto&entry:indices_)if(entry.columns==count&&entry.runtime.lock()==rt)return entry;
    IndexCache result{rt,count,rt->indices(repeat_indices(slots,size,count)),{}};
    if(complete&&!identity)result.input=rt->indices(repeat_indices(inverse_indices(slots),size,count));
    const auto cost=index_bytes(result.input)+index_bytes(result.output);
    if(cost<=index_cache_bytes){
        std::size_t retained=0;for(const auto&entry:indices_)retained+=index_bytes(entry.input)+index_bytes(entry.output);
        while(!indices_.empty()&&(indices_.size()>=4||retained+cost>index_cache_bytes)){
            retained-=index_bytes(indices_.front().input)+index_bytes(indices_.front().output);indices_.erase(indices_.begin());
        }
        indices_.push_back(result);
    }
    return result;
}
std::size_t RestrictedDensityBatch::storage_bytes()const{
    std::lock_guard lock(mutex_);
    std::size_t bytes=sizeof(*this)+slots.capacity()*sizeof(Index)+local->storage_bytes();
    for(const auto&pattern:patterns)bytes+=sizeof(pattern)+pattern.capacity()*sizeof(Index);
    for(const auto&entry:indices_)bytes+=sizeof(entry)+index_bytes(entry.input)+index_bytes(entry.output);
    return bytes;
}
Array RestrictedDensityBatch::group(const std::shared_ptr<Runtime>&rt,const Array&values)const{if(identity)return values.view(local->size,columns*values.cols);auto ix=indices(rt,values.cols);return complete?runtime_ops::gather(*rt,values,ix.input,local->size,columns*values.cols):runtime_ops::placed(*rt,{values},{ix.output},local->size,columns*values.cols);}
Array RestrictedDensityBatch::restore(const std::shared_ptr<Runtime>&rt,const Array&values,std::size_t count)const{if(identity)return values.view(layout->size,count);auto ix=indices(rt,count);return runtime_ops::gather(*rt,values,ix.output,layout->size,count);}
} // namespace hb::execution
