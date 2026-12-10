#pragma once
#include "execution/context.hpp"
#include "structure/relations.hpp"
#include <mutex>

namespace hb::execution {

class DensityCoordinates : public std::enable_shared_from_this<DensityCoordinates> {
public:
    const algebra::Space space;
    const CoordinatePtr selection;
    const std::size_t dimension, size, hash;
    DensityCoordinates(algebra::Space space, CoordinatePtr positions = {});
    bool restricted() const { return bool(selection); }
    std::vector<Index> positions() const;
    algebra::CoordinateRelationPtr support() const;
    std::optional<std::vector<std::vector<Index>>> blocks() const;
    std::size_t storage_bytes() const;
    bool operator==(const DensityCoordinates&) const;
    Indices indices(const std::shared_ptr<Runtime>& runtime,std::size_t columns=1) const;
    Array pack(Runtime& runtime,const Resident& data,bool check=true) const;
    Array pack_columns(Runtime& runtime,const Array& data) const;
    Array unpack(Runtime& runtime,const Array& data) const;
private:
    mutable std::mutex mutex_;
    CoordinatePtr canonical_;
    mutable bool blocks_read_=false;
    mutable std::optional<std::vector<std::vector<Index>>> blocks_;
    mutable std::size_t blocks_bytes_=0,index_bytes_=0;
    struct IndexCache{std::weak_ptr<Runtime> runtime;std::size_t columns;Indices values;};
    mutable std::vector<IndexCache> indices_;
};
using DensityCoordinatesPtr=std::shared_ptr<const DensityCoordinates>;
DensityCoordinatesPtr density_coordinates(const algebra::Space&space,CoordinatePtr positions={});
DensityCoordinatesPtr effective_density_coordinates(const algebra::Space&space,
    const std::vector<algebra::Expr>& coherent,const std::vector<algebra::Expr>& channels,
    const algebra::CoordinateRelationPtr& input,const std::vector<Index>& silent={});

struct DensityPermutation {
    std::vector<Index> gather,restore;
    std::size_t active,spectators;
};
DensityPermutation density_permutation(const algebra::Space&space,const std::vector<std::size_t>&axes,
                                       std::size_t columns=1);
Array grouped_density(const std::shared_ptr<Runtime>&runtime,const Array&value,
                      const algebra::Space&space,const std::vector<std::size_t>&axes);
Array ungrouped_density(const std::shared_ptr<Runtime>&runtime,const Array&value,
                        const algebra::Space&space,const std::vector<std::size_t>&axes,std::size_t columns);
std::vector<Index> grouped_projector_indices(const algebra::Space&space,const std::vector<std::size_t>&axes);
std::vector<Index> permuted_indices(const std::vector<std::size_t>&dimensions,const std::vector<std::size_t>&order);
std::vector<Index> repeat_indices(const std::vector<Index>&indices,std::size_t dimension,std::size_t columns);

class RestrictedDensityBatch : public std::enable_shared_from_this<RestrictedDensityBatch> {
public:
    DensityCoordinatesPtr layout,local;
    std::vector<Index> slots;
    std::size_t columns,size;
    bool complete,identity;
    std::vector<std::vector<Index>> patterns;
    RestrictedDensityBatch(DensityCoordinatesPtr layout,DensityCoordinatesPtr local,
                           std::vector<Index> slots,std::size_t columns);
    static std::shared_ptr<RestrictedDensityBatch> analyze(DensityCoordinatesPtr layout,
                            const std::vector<std::size_t>&axes,const algebra::Space&active);
    Array group(const std::shared_ptr<Runtime>&runtime,const Array&values) const;
    Array restore(const std::shared_ptr<Runtime>&runtime,const Array&values,std::size_t columns) const;
    std::size_t storage_bytes() const;
private:
    struct IndexCache{std::weak_ptr<Runtime> runtime;std::size_t columns;Indices output,input;};
    mutable std::vector<IndexCache> indices_;
    mutable std::mutex mutex_;
    std::size_t metadata_bytes_=0;
    mutable std::size_t index_bytes_=0;
    IndexCache indices(const std::shared_ptr<Runtime>&runtime,std::size_t columns)const;
};

} // namespace hb::execution
