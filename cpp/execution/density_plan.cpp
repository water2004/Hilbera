#include "execution/density_plan.hpp"
#include "operators/measurement.hpp"
#include "propagation/exponential.hpp"
#include "propagation/linear_flow.hpp"
#include "propagation/spectral.hpp"
#include "runtime/host_blas.hpp"
#include "runtime/runtime_ops.hpp"
#include <algorithm>
#include <deque>
#include <cmath>
#include <set>
#include <tuple>

namespace hb::execution {
namespace {
using algebra::Expr;
using algebra::Rational;
using structure::SparseEntries;
using structure::SparseModes;
using Groups=std::vector<SparseModes>;
std::vector<Expr> owners(const std::shared_ptr<Kernel>&kernel){auto result=kernel->coherent;result.insert(result.end(),kernel->channels.begin(),kernel->channels.end());return result;}
std::vector<Expr> owners(const std::vector<std::shared_ptr<DensityPlan>>&flows){std::vector<Expr>result;for(const auto&flow:flows)result.insert(result.end(),flow->ownership_terms.begin(),flow->ownership_terms.end());return result;}
constexpr double tau=6.283185307179586476925286766559;
Complex entry(const SparseEntries&values,std::size_t row,std::size_t col){auto it=values.find({row,col});return it==values.end()?Complex{}:it->second;}
const SparseEntries& mode(const SparseModes&modes,const Rational&w){static const SparseEntries empty;auto it=modes.find(w);return it==modes.end()?empty:it->second;}
bool stationary(const SparseModes&modes){for(const auto&[w,e]:modes)if(w)return false;return true;}
bool diagonal(const SparseModes&modes){for(const auto&[w,entries]:modes)for(const auto&[ij,z]:entries)if(ij.first!=ij.second)return false;return true;}
Array dense(Runtime&rt,std::size_t size,const SparseEntries&entries){std::vector<Complex>values(checked_area(size,size));for(const auto&[ij,z]:entries)values[ij.first+size*ij.second]=z;return rt.upload(size,size,values.data());}
std::optional<std::vector<std::size_t>> positions(const DensityCoordinatesPtr&coordinates){if(!coordinates->selection)return {};return std::vector<std::size_t>(coordinates->selection->positions.begin(),coordinates->selection->positions.end());}
std::vector<std::size_t> channels(const std::vector<Index>&silent){return {silent.begin(),silent.end()};}
std::vector<Rational> frequencies(const SparseModes&modes){std::vector<Rational>result;for(const auto&[w,e]:modes)result.push_back(w);return result;}
std::size_t sparse_metadata_bytes(const SparseModes&modes){std::size_t bytes=sizeof(modes);for(const auto&[w,entries]:modes)bytes+=sizeof(w)+sizeof(entries)+64+(w.bit_size()+7)/8+entries.size()*(sizeof(algebra::Coordinate)+sizeof(Complex)+48);return bytes;}
std::optional<SparseModes> density_modes(const Groups&groups,const DensityCoordinatesPtr&coordinates,const std::vector<Index>&silent){return structure::density_generator_modes(groups,coordinates->dimension,positions(coordinates),channels(silent));}

std::shared_ptr<Kernel> amplitude_kernel(const std::shared_ptr<Kernel>&kernel,const Groups&groups){
    auto d=kernel->space.numeric_dim();const auto&h=mode(groups[1],Rational(0));std::set<double> energies;for(std::size_t i=0;i<d;++i)energies.insert(entry(h,i,i).real());if(energies.empty())return kernel;double lo=*energies.begin(),hi=*energies.rbegin(),center=lo/2+hi/2;
    auto distinct=[&](double origin){std::optional<double>previous;for(auto energy:energies){double value=kernel->context->runtime->fp32?double(float(energy-origin)):energy-origin;if(!std::isfinite(value)||previous&&*previous==value)return false;previous=value;}return true;};
    if(std::abs(center)<=2*std::max(hi-center,center-lo)&&(!kernel->context->runtime->fp32||distinct(0)))return kernel;if(!distinct(center))return {};
    SparseEntries shifted=h;for(std::size_t i=0;i<d;++i){auto z=entry(shifted,i,i)-center;if(z!=Complex{})shifted[{i,i}]=z;else shifted.erase({i,i});}
    auto csr=structure::csr_entries(d,shifted);auto leaf=std::make_shared<algebra::SparseLeaf>(std::move(csr.values),std::vector<std::size_t>(csr.columns.begin(),csr.columns.end()),std::vector<std::size_t>(csr.offsets.begin(),csr.offsets.end()));auto expression=algebra::make_expression("csr",{},kernel->space,kernel->space,false,{},0,{},std::move(leaf));return std::make_shared<Kernel>(kernel->context,kernel->space,std::vector<Expr>{expression},kernel->channels);
}
std::unique_ptr<LinearFlow> feed_forward(const std::shared_ptr<Runtime>&rt,std::size_t size,const SparseModes&modes,std::size_t*storage=nullptr){
    std::vector<SparseEntries>harmonics;for(const auto&[w,e]:modes)if(w)harmonics.push_back(e);auto support=structure::feed_forward_support(mode(modes,Rational(0)),harmonics);if(!support)return {};auto&sources=support->first;auto&targets=support->second;std::size_t inner=sources.size()+targets.size(),item=rt->fp32?8:16;long double matrix_size=static_cast<long double>(inner)*inner;if(harmonics.size()*matrix_size>std::max<long double>((8u<<20)/item,2.L*size*size))return {};
    std::map<std::size_t,std::size_t>index;for(auto i:targets)index[i]=index.size();for(auto i:sources)index[i]=index.size();std::set<std::size_t>input(sources.begin(),sources.end()),output(targets.begin(),targets.end());SparseEntries blocks;for(const auto&[ij,z]:mode(modes,Rational(0)))if((output.count(ij.first)&&output.count(ij.second))||(input.count(ij.first)&&input.count(ij.second)))blocks[{index.at(ij.first),index.at(ij.second)}]=z;
    std::vector<std::tuple<double,double,Array>>feed;
    for(const auto&[w,entries]:modes)if(w){auto block=blocks;for(const auto&[ij,z]:entries)block[{index.at(ij.first),index.at(ij.second)}]=z;std::vector<Complex>diagonals;double lo=std::numeric_limits<double>::infinity(),hi=-lo;for(std::size_t i=0;i<inner;++i){Complex z=entry(block,i,i)+Complex(0,i>=targets.size()?w.real64():0);diagonals.push_back(z);lo=std::min(lo,z.imag());hi=std::max(hi,z.imag());}double center=lo/2+hi/2,limit=rt->fp32?std::numeric_limits<float>::max():std::numeric_limits<double>::max();if(!std::isfinite(center))return {};for(std::size_t i=0;i<inner;++i){if(std::abs(diagonals[i].imag()-center)>limit)return {};block[{i,i}]=diagonals[i]-Complex(0,center);}feed.emplace_back(w.real64(),center,dense(*rt,inner,block));}
    if(storage)*storage=(size*size+feed.size()*inner*inner)*item+(sources.size()+targets.size())*sizeof(Index);
    return std::make_unique<LinearFlow>(rt,dense(*rt,size,mode(modes,Rational(0))),std::move(feed),std::vector<Index>(sources.begin(),sources.end()),std::vector<Index>(targets.begin(),targets.end()));
}
struct ClosedBlocks {
    std::vector<Indices>indices;
    std::vector<Array>generators;
    std::vector<OperatorAction>operators;
    std::optional<Indices>other;
    std::size_t other_count=0,size=0;
    std::optional<double>duration;
    std::size_t prepared_bytes=0,operator_bytes=0;
    std::size_t storage_bytes(std::size_t item)const{
        return prepared_bytes+operator_bytes+operators.capacity()*sizeof(OperatorAction);
    }
    std::optional<Array> apply(Runtime&rt,const Array&state,const Options&options){
        if(state.cols!=1)return {};if(other&&rt.max_abs(runtime_ops::gather(rt,state,*other,other_count,1))!=0)return {};
        if(!duration||*duration!=options.duration){operators.clear();operator_bytes=0;for(const auto&g:generators){operators.emplace_back(exponential(rt,g,options.duration));operator_bytes+=g.size()*(rt.fp32?8:16);}duration=options.duration;}
        std::vector<Array>blocks;for(std::size_t i=0;i<generators.size();++i){auto n=generators[i].rows;blocks.push_back(kraus_action(rt,{operators[i]},runtime_ops::gather(rt,state,indices[i],n,n)));}return runtime_ops::placed(rt,blocks,indices,size,1);
    }
};
std::unique_ptr<ClosedBlocks> closed_blocks(const std::shared_ptr<Kernel>&kernel,const DensityCoordinatesPtr&coordinates,const Groups&groups){
    if(!coordinates->restricted())return {};auto blocks=coordinates->blocks();if(!blocks||!stationary(groups[1]))return {};const auto&h=mode(groups[1],Rational(0));if(h.empty())return {};std::map<std::size_t,std::size_t>owners;for(std::size_t k=0;k<blocks->size();++k)for(auto i:(*blocks)[k])owners[i]=k;std::set<std::size_t>damped,coupled;
    // A rounded sparse coefficient is not an independence certificate. Use
    // original amplitude support for closure, including every coherent term.
    for(const auto&e:kernel->channels){auto proof=structure::expression_support(e);if(!proof||proof->unknown)return {};for(const auto&ij:proof->entries)if(owners.count(ij.second))damped.insert(owners.at(ij.second));}
    for(const auto&e:kernel->coherent){auto proof=structure::expression_support(e);if(!proof||proof->unknown)return {};for(const auto&ij:proof->entries)if(owners.count(ij.second)&&(!owners.count(ij.first)||owners.at(ij.first)!=owners.at(ij.second)))coupled.insert(owners.at(ij.second));}
    std::map<Index,Index>compressed;for(std::size_t i=0;i<coordinates->size;++i)compressed[coordinates->selection->positions[i]]=i;auto result=std::make_unique<ClosedBlocks>();result->size=coordinates->size;std::vector<Index>other;auto&rt=*kernel->context->runtime;
    for(std::size_t k=0;k<blocks->size();++k){const auto&inside=(*blocks)[k];std::vector<Index>positions;for(auto j:inside)for(auto i:inside)positions.push_back(compressed.at(i+coordinates->dimension*j));if(!damped.count(k)&&!coupled.count(k)){std::vector<Complex>g;for(auto j:inside)for(auto i:inside)g.push_back(Complex(0,-1)*entry(h,i,j));result->generators.push_back(rt.upload(inside.size(),inside.size(),g.data()));result->indices.push_back(rt.indices(positions));}else other.insert(other.end(),positions.begin(),positions.end());}
    if(result->generators.empty())return {};if(!other.empty()){result->other=rt.indices(other);result->other_count=other.size();}
    result->prepared_bytes=sizeof(*result)+(result->other?result->other->size*sizeof(Index):0)
        +result->indices.capacity()*sizeof(Indices)+result->generators.capacity()*sizeof(Array);
    for(const auto& ix:result->indices)result->prepared_bytes+=ix.size*sizeof(Index);
    for(const auto& g:result->generators)result->prepared_bytes+=g.size()*(rt.fp32?8:16);
    return result;
}

class BasicDensityPlan final:public DensityPlan {
    std::shared_ptr<Kernel>kernel_;
    bool owns_kernel_=false;
    std::vector<Index>silent_;
    bool unrecycled_=false,static_endpoint_=false,invariant_=false;
    std::vector<std::pair<double,Array>>rates_;
    bool diagonal_=false;
    std::unique_ptr<LinearFlow>linear_,feed_;
    std::unique_ptr<SparseFlow>sparse_;
    std::optional<SparseArray>spectral_mode_;
    std::unique_ptr<SpectralDensity>spectral_;
    bool spectral_tried_=false;
    double spectral_credit_=0,fastest_=0,feed_work_=std::numeric_limits<double>::infinity();
    std::optional<SparseModes>feed_modes_;
    std::unique_ptr<ClosedBlocks>closed_;
    std::optional<Array>endpoint_;
    double endpoint_duration_=0,endpoint_rtol_=0;
    std::size_t bytes_=0,feed_bytes_=0,feed_metadata_bytes_=0,endpoint_preparations_=0,direct_actions_=0;
    std::optional<Array> cached(const Options&o)const{if(endpoint_&&endpoint_duration_==o.duration&&endpoint_rtol_<=o.rtol)return endpoint_;return {};}
    void retain(Array value,const Options&o){if(value.size()*(context->runtime->fp32?8:16)<=256u*1024*1024){endpoint_=std::move(value);++endpoint_preparations_;endpoint_duration_=o.duration;endpoint_rtol_=o.rtol;}}
    Array diagonal_apply(const Array&value,const Options&o){auto&rt=*context->runtime;if(rates_.empty()||!o.duration)return value;if(rates_.size()==1&&rates_[0].first==0)return runtime_ops::diagonal_exp(rt,rates_[0].second,value,o.duration);std::vector<Array>arrays;std::vector<Complex>weights;for(const auto&[w,a]:rates_){double half=w*(o.duration/2);arrays.push_back(a);weights.push_back(half==0?Complex(o.duration):o.duration*std::exp(Complex(0,w*o.start))*std::exp(Complex(0,half))*std::sin(half)/half);}return runtime_ops::diagonal_exp(rt,runtime_ops::combination(rt,arrays,weights),value,1);}
    SpectralDensity* spectral(const Options&o,std::size_t columns,bool matrix){
        if(!spectral_mode_||!o.duration||!columns)return {};if(spectral_tried_)return spectral_.get();double n=coordinates->size,workers=context->runtime->device<0?host_blas::threads():1;double square=n*n*n/(8*std::max(1.,workers)),setup=n*n*n+2*square,direct,action;
        if(matrix){auto work=sparse_->matrix_work(o);direct=work.first+work.second*square;action=square+n*n;}else{direct=columns*sparse_->action_work(o);action=columns*(2*n*n+n);}if(direct<=action)return {};spectral_credit_+=(direct-action)/setup;if(spectral_credit_<1)return {};spectral_tried_=true;spectral_credit_=0;spectral_=std::make_unique<SpectralDensity>(context->runtime,*spectral_mode_,coordinates->dimension);bytes_+=spectral_->storage_bytes();return spectral_.get();
    }
    bool prepare_structured(const Groups&groups,std::optional<SparseModes>modes){
        auto&rt=*context->runtime;auto size=coordinates->size,d=coordinates->dimension;const auto&drift=groups[0];
        if(!coordinates->restricted()&&unrecycled_&&diagonal(drift)){
            std::set<Rational>frequencies;for(const auto&[w,e]:drift){frequencies.insert(w);frequencies.insert(-w);}if(static_cast<long double>(frequencies.size())*size*(rt.fp32?8:16)>128u*1024*1024)return false;
            for(const auto&w:frequencies){std::vector<Complex>values;values.reserve(size);const auto&a=mode(drift,w),&b=mode(drift,-w);for(std::size_t j=0;j<d;++j)for(std::size_t i=0;i<d;++i)values.push_back(entry(a,i,i)+std::conj(entry(b,j,j)));rates_.push_back({w.real64(),rt.upload(size,1,values.data())});bytes_+=size*(rt.fp32?8:16);}diagonal_=true;return true;
        }
        if(!modes)modes=density_modes(groups,coordinates,silent_);if(!modes)return false;
        if(diagonal(*modes)){for(const auto&[w,e]:*modes){std::vector<Complex>values(size);for(std::size_t i=0;i<size;++i)values[i]=entry(e,i,i);rates_.push_back({w.real64(),rt.upload(size,1,values.data())});bytes_+=size*(rt.fp32?8:16);}diagonal_=true;return true;}
        std::size_t nnz=0;for(const auto&[w,e]:*modes)nnz+=e.size();std::size_t item=rt.fp32?8:16;long double csr=(item+8.L)*nnz+8.L*(size+1)*modes->size(),dense_size=static_cast<long double>(item)*size*size*modes->size();
        if(dense_size<=std::max<long double>(4096,csr)){std::vector<std::pair<double,Array>>arrays;for(const auto&[w,e]:*modes)arrays.push_back({w.real64(),dense(rt,size,e)});linear_=std::make_unique<LinearFlow>(context->runtime,std::move(arrays),structure::fundamental_period(frequencies(*modes)));return true;}
        if(modes->size()==1&&!modes->begin()->first){auto arrays=structure::csr_entries(size,modes->begin()->second);sparse_=std::make_unique<SparseFlow>(context->runtime,size,arrays.offsets,arrays.columns,arrays.values);if(size<=rt.eigenbasis_limit()&&(rt.fp32||!structure::triangular_jordan_edge(modes->begin()->second)))spectral_mode_=sparse_->constant_mode();}
        else{std::vector<std::pair<double,SparseArray>>arrays;for(const auto&[w,e]:*modes){auto csr=structure::csr_entries(size,e);arrays.push_back({w.real64(),rt.sparse(size,size,csr.offsets,csr.columns,csr.values)});fastest_=std::max(fastest_,std::abs(w.real64()));}sparse_=std::make_unique<SparseFlow>(context->runtime,std::move(arrays),std::numeric_limits<double>::infinity(),structure::fundamental_period(frequencies(*modes)));}
        if(fastest_){std::vector<SparseEntries>harmonics;for(const auto&[w,e]:*modes)if(w)harmonics.push_back(e);if(8.L*size*size*item<=8u*1024*1024){auto support=structure::feed_forward_support(mode(*modes,Rational(0)),harmonics);if(support){double inner=support->first.size()+support->second.size();if((8.L*size*size+(harmonics.size()+7)*inner*inner)*item<=8u*1024*1024)feed_work_=(double(size)*size*size+harmonics.size()*inner*inner*inner)/(nnz+3.*size);}}feed_modes_=std::move(modes);feed_metadata_bytes_=sparse_metadata_bytes(*feed_modes_);}
        return true;
    }
public:
    BasicDensityPlan(std::shared_ptr<Kernel>kernel,DensityCoordinatesPtr coordinates,std::vector<Index>silent,
                     std::optional<Groups>groups={},std::optional<SparseModes>modes={})
      :DensityPlan(kernel->context,std::move(coordinates),owners(kernel)),kernel_(std::move(kernel)),silent_(std::move(silent)){
        auto owner=context.lock();ContextTransaction transaction(*owner,ownership_terms);
        if(!groups&&kernel_->verified_hamiltonian())groups=kernel_->sparse_modes();
        unrecycled_=silent_.size()==kernel_->channels.size();static_endpoint_=!kernel_->analysis->timed||(unrecycled_&&groups&&stationary((*groups)[0]));
        bool amplitude=unrecycled_&&!this->coordinates->restricted()&&groups&&stationary((*groups)[0])&&stationary((*groups)[1])&&!diagonal((*groups)[0]);
        auto centered=amplitude?amplitude_kernel(kernel_,*groups):std::shared_ptr<Kernel>{};bool structured=false;
        if(centered){owns_kernel_=centered!=kernel_;kernel_=std::move(centered);}else if(groups)structured=prepare_structured(*groups,std::move(modes));
        if(structured&& !diagonal_)closed_=closed_blocks(kernel_,this->coordinates,*groups);
        if(!structured){if(!this->coordinates->restricted())invariant_=true;else{auto closure=effective_density_coordinates(kernel_->space,kernel_->coherent,kernel_->channels,this->coordinates->support(),silent_);invariant_=closure->support()&&*closure->support()==*this->coordinates->support();}}
    }
    Array apply_impl(const Array&value,const Options&requested)override{
        auto&rt=*context->runtime;auto options=kernel_->options(requested);
        if(closed_)if(auto result=closed_->apply(rt,value,options))return *result;
        if(diagonal_)return diagonal_apply(value,options);if(linear_)return linear_->apply(value,options);
        if(sparse_){if(feed_modes_&&value.cols*options.duration*fastest_/(tau/8)>feed_work_){feed_=feed_forward(context->runtime,coordinates->size,*feed_modes_,&feed_bytes_);feed_modes_.reset();feed_metadata_bytes_=0;}if(feed_)return feed_->apply(value,options);if(auto result=cached(options))return runtime_ops::product(rt,*result,value,false,false);if(auto basis=spectral(options,value.cols,false))if(auto result=basis->apply(value,options.duration,options.rtol))return *result;++direct_actions_;return sparse_->apply(value,options);}
        if(coordinates->restricted()){++direct_actions_;return kernel_->core()->density_projected(value,options,coordinates->selection->positions,silent_,invariant_);}
        if(static_endpoint_&&!unrecycled_)if(auto result=cached(options))return runtime_ops::product(rt,*result,value,false,false);
        ++direct_actions_;return kernel_->core()->density(value,options,silent_);
    }
    Array matrix_impl(const Options&requested)override{
        auto&rt=*context->runtime;auto options=kernel_->options(requested);
        if(diagonal_){auto weights=diagonal_apply(runtime_ops::full(rt,coordinates->size,1,1.),options);std::vector<Index>ix;ix.reserve(coordinates->size);for(std::size_t i=0;i<coordinates->size;++i)ix.push_back(i*(coordinates->size+1));return runtime_ops::placed(rt,{weights},{rt.indices(ix)},coordinates->size,coordinates->size);}
        if(linear_)if(auto result=linear_->matrix(options))return *result;
        if(sparse_){if(fastest_){if(feed_modes_){feed_=feed_forward(context->runtime,coordinates->size,*feed_modes_,&feed_bytes_);feed_modes_.reset();feed_metadata_bytes_=0;}if(feed_)if(auto result=feed_->matrix(options))return *result;}else{if(auto result=cached(options))return *result;std::optional<Array>result;if(auto basis=spectral(options,coordinates->size,true))result=basis->matrix(options.duration,options.rtol);if(!result)result=sparse_->matrix(options);if(result){retain(*result,options);return *result;}}}
        else if(!linear_&&!coordinates->restricted()&&static_endpoint_){if(!unrecycled_)if(auto result=cached(options))return *result;if(auto result=kernel_->core()->density_matrix(options,silent_)){if(!unrecycled_)retain(*result,options);return *result;}}
        return DensityPlan::matrix_impl(options);
    }
    std::map<std::string,std::size_t> diagnostics()const override{
        return {{"diagonal",diagonal_},{"dense",bool(linear_)},{"sparse",bool(sparse_)},
                {"feed_forward",bool(feed_)},{"spectral_attempts",spectral_tried_?1u:0u},
                {"spectral_bytes",spectral_?spectral_->storage_bytes():0},
                {"endpoint_preparations",endpoint_preparations_},
                {"endpoint_bytes",endpoint_?endpoint_->size()*(context->runtime->fp32?8:16):0},
                {"direct_actions",direct_actions_},{"closed_blocks",closed_?closed_->generators.size():0}};
    }
    std::string strategy()const override{return diagonal_?"diagonal":linear_?"dense":sparse_?"sparse":coordinates->restricted()?"projected":"general";}
    void retained_kernels(std::vector<std::shared_ptr<Kernel>>& output)const override{if(!owns_kernel_)output.push_back(kernel_);}
    std::size_t storage_bytes()const override{
        const auto item=context->runtime->fp32?8:16;
        return sizeof(*this)+bytes_+silent_.capacity()*sizeof(Index)+ownership_terms.capacity()*sizeof(Expr)
             +(endpoint_?endpoint_->size()*item:0)+(closed_?closed_->storage_bytes(item):0)+feed_metadata_bytes_
             +(linear_?linear_->storage_bytes():0)+(feed_?feed_->storage_bytes():0)+(sparse_?sparse_->storage_bytes():0)
             +(owns_kernel_?kernel_->storage_bytes():0);
    }
};

class LocalDensityPlan final:public DensityPlan {
    std::shared_ptr<DensityPlan>local_;
    std::vector<std::size_t>axes_;
    std::shared_ptr<RestrictedDensityBatch>batch_;
    struct Permutation{std::size_t columns,active,rest;Indices forward,reverse;};
    std::vector<Permutation>permutations_;
    std::size_t permutation_bytes_=0;
    Permutation permutation(std::size_t columns){
        for(const auto&p:permutations_)if(p.columns==columns)return p;
        auto p=density_permutation(coordinates->space,axes_,columns);
        Permutation result{columns,p.active,p.spectators,context->runtime->indices(p.gather),context->runtime->indices(p.restore)};
        constexpr std::size_t limit=16u<<20;
        const auto cost=(result.forward.size+result.reverse.size)*sizeof(Index);
        if(cost<=limit){
            while(!permutations_.empty()&&(permutations_.size()>=4||permutation_bytes_+cost>limit)){
                permutation_bytes_-=(permutations_.front().forward.size+permutations_.front().reverse.size)*sizeof(Index);permutations_.erase(permutations_.begin());
            }
            permutations_.push_back(result);permutation_bytes_+=cost;
        }
        return result;
    }
public:
    LocalDensityPlan(DensityCoordinatesPtr coordinates,std::shared_ptr<Kernel>kernel,std::vector<std::size_t>axes,
                     std::vector<Index>silent,std::shared_ptr<RestrictedDensityBatch>batch={},
                     std::optional<Groups>groups={},std::optional<SparseModes>modes={})
      :DensityPlan(kernel->context,std::move(coordinates),owners(kernel)),axes_(std::move(axes)),batch_(std::move(batch)){
        auto local=batch_?batch_->local:density_coordinates(kernel->space);local_=std::make_shared<BasicDensityPlan>(std::move(kernel),std::move(local),std::move(silent),std::move(groups),std::move(modes));
    }
    Array apply_impl(const Array&value,const Options&options)override{
        auto runtime=context->runtime;
        if(batch_){auto grouped=batch_->group(runtime,value);return batch_->restore(runtime,local_->apply(grouped,options),value.cols);}
        auto p=permutation(value.cols);auto grouped=runtime_ops::gather(*runtime,value,p.forward,p.active*p.active,p.rest*p.rest*value.cols);auto result=local_->apply(grouped,options);return runtime_ops::gather(*runtime,result,p.reverse,coordinates->size,value.cols);
    }
    std::vector<std::size_t>propagation_dimensions()const override{return local_->propagation_dimensions();}
    std::map<std::string,std::size_t>diagnostics()const override{return local_->diagnostics();}
    std::string strategy()const override{return batch_?"tensor-restricted":"tensor-full";}
    void retained_kernels(std::vector<std::shared_ptr<Kernel>>& output)const override{local_->retained_kernels(output);}
    std::size_t storage_bytes()const override{
        return sizeof(*this)+axes_.capacity()*sizeof(std::size_t)+ownership_terms.capacity()*sizeof(Expr)
            +local_->storage_bytes()+(batch_?batch_->storage_bytes():0)
            +permutations_.capacity()*sizeof(Permutation)+permutation_bytes_;
    }
};
class ProductDensityPlan final:public DensityPlan {
    std::vector<std::shared_ptr<DensityPlan>>flows_;
public:
    ProductDensityPlan(std::vector<std::shared_ptr<DensityPlan>>flows):DensityPlan(flows.front()->context,flows.front()->coordinates,owners(flows)),flows_(std::move(flows)){}
    Array apply_impl(const Array&value,const Options&options)override{auto result=value;for(const auto&flow:flows_)result=flow->apply(result,options);return result;}
    std::vector<std::size_t>propagation_dimensions()const override{std::vector<std::size_t>dimensions;for(const auto&flow:flows_){auto local=flow->propagation_dimensions();dimensions.insert(dimensions.end(),local.begin(),local.end());}return dimensions;}
    std::map<std::string,std::size_t>diagnostics()const override{std::map<std::string,std::size_t>result;for(const auto&flow:flows_)for(const auto&[key,value]:flow->diagnostics())result[key]+=value;return result;}
    std::string strategy()const override{return "tensor";}
    void retained_kernels(std::vector<std::shared_ptr<Kernel>>& output)const override{for(const auto& flow:flows_)flow->retained_kernels(output);}
    std::size_t storage_bytes()const override{std::size_t result=0;for(const auto&flow:flows_)result+=flow->storage_bytes();return result;}
};
struct DensityWork{double size=0,entries=0,norm=0,frequency=0;std::optional<std::vector<std::size_t>>columns;bool diagonal=true,timed=false;};
DensityWork density_work(const std::optional<Groups>&groups,const DensityCoordinatesPtr&coordinates,const std::vector<Index>&silent,const std::optional<SparseModes>&modes){
    DensityWork work;work.size=coordinates->size;
    if(modes){work.columns=std::vector<std::size_t>(coordinates->size);std::vector<double>magnitudes(coordinates->size);for(const auto&[w,e]:*modes){work.frequency=std::max(work.frequency,std::abs(w.real64()));work.timed=work.timed||bool(w);for(const auto&[ij,z]:e){++(*work.columns)[ij.second];magnitudes[ij.second]+=std::abs(z);work.diagonal=work.diagonal&&ij.first==ij.second;}}for(auto count:*work.columns)work.entries+=count;for(auto value:magnitudes)work.norm=std::max(work.norm,value);return work;}
    if(!groups){work.entries=work.size*std::max<std::size_t>(1,coordinates->dimension);work.norm=1;work.diagonal=false;work.timed=true;return work;}
    const auto&drift=(*groups)[0];for(const auto&[w,entries]:drift){work.entries+=2*coordinates->dimension*entries.size();std::map<std::size_t,double>sums;for(const auto&[ij,z]:entries){sums[ij.second]+=std::abs(z);work.diagonal=work.diagonal&&ij.first==ij.second;}double maximum=0;for(const auto&[i,value]:sums)maximum=std::max(maximum,value);work.norm+=2*maximum;}
    for(std::size_t channel=2;channel<groups->size();++channel){if(std::find(silent.begin(),silent.end(),Index(channel-2))!=silent.end())continue;double count=0;std::map<std::size_t,double>rows,columns;for(const auto&[w,e]:(*groups)[channel]){count+=e.size();for(const auto&[ij,z]:e){rows[ij.first]+=std::abs(z);columns[ij.second]+=std::abs(z);work.diagonal=work.diagonal&&ij.first==ij.second;}}work.entries+=count*count;double a=0,b=0;for(const auto&[i,value]:rows)a=std::max(a,value);for(const auto&[i,value]:columns)b=std::max(b,value);work.norm+=a*b;}
    for(const auto&group:*groups)for(const auto&[w,e]:group){work.frequency=std::max(work.frequency,std::abs(w.real64()));work.timed=work.timed||bool(w);}return work;
}
double action_cost(const DensityWork&work,double columns,const Options&o,bool prepared,bool repeated,bool fp32){
    double n=work.size,nnz=work.entries,setup=prepared?0:16*(nnz+n);if(work.diagonal)return setup+3*n*columns;double degree=std::max(2.,-std::log10(std::max(o.rtol,1e-16))),stages=degree*std::max({1.,o.duration*work.norm,o.duration*work.frequency*8/tau}),direct=stages*(nnz+3*n)*columns;double item=fp32?8:16,dense=n*n*item;if(!work.timed&&8*dense<=8*1024*1024&&dense<=std::max(4096.,(item+8)*nnz+8*(n+1))){double products=repeated?0:3+std::ceil(std::log10(1+o.duration*work.norm));direct=std::min(direct,products*n*n*n/8+n*n*columns);}return setup+direct;
}
struct TensorSpec{ModelComponent component;std::vector<Index>silent;std::shared_ptr<RestrictedDensityBatch>batch;std::optional<Groups>groups;std::optional<SparseModes>modes;DensityWork work,full_work;};
class ChoiceDensityPlan final:public DensityPlan {
    std::shared_ptr<PreparedModel>model_;
    std::vector<Index>silent_;
    std::vector<TensorSpec>specifications_;
    bool compact_;
    DensityWork global_;
    std::map<std::string,std::shared_ptr<DensityPlan>>flows_;
    std::map<std::string,std::tuple<double,double,double,double,double>>previous_;
    std::string selected_="restricted";
    std::size_t specification_bytes_=0;
    double cost(const std::string&name,const Array&value,const Options&options){
        bool prepared=flows_.count(name),repeated=prepared&&previous_[name]==std::make_tuple(options.start,options.duration,options.rtol,options.atol,options.max_step);bool fp32=context->runtime->fp32;
        if(name=="restricted")return action_cost(global_,value.cols,options,prepared,repeated,fp32);double result=0,full=double(coordinates->dimension)*coordinates->dimension;
        for(const auto&spec:specifications_){const auto&batch=*spec.batch;double count,traffic;const DensityWork*work;
            if(name=="tensor-restricted"){count=batch.columns*value.cols;work=&spec.work;traffic=batch.identity?0:batch.complete?2*batch.size:batch.size+2*coordinates->size;}
            else{count=full/spec.full_work.size*value.cols;work=&spec.full_work;traffic=2*full;}
            result+=action_cost(*work,count,options,prepared,repeated,fp32)+traffic*value.cols;
        }
        if(name=="tensor-full")result+=(full+2*coordinates->size)*value.cols;return result;
    }
    std::shared_ptr<DensityPlan>prepare(const std::string&name){
        auto existing=flows_.find(name);if(existing!=flows_.end())return existing->second;std::shared_ptr<DensityPlan>result;
        if(name=="restricted")result=std::make_shared<BasicDensityPlan>(model_->full,coordinates,silent_);
        else{bool compact=name=="tensor-restricted";auto layout=compact?coordinates:density_coordinates(coordinates->space);std::vector<std::shared_ptr<DensityPlan>>flows;for(const auto&spec:specifications_){auto modes=compact||!spec.batch->local->restricted()?spec.modes:std::optional<SparseModes>{};flows.push_back(std::make_shared<LocalDensityPlan>(layout,spec.component.kernel,spec.component.axes,spec.silent,compact?spec.batch:std::shared_ptr<RestrictedDensityBatch>{},spec.groups,std::move(modes)));}result=flows.size()==1?flows.front():std::make_shared<ProductDensityPlan>(std::move(flows));}
        flows_.emplace(name,result);return result;
    }
public:
    ChoiceDensityPlan(std::shared_ptr<PreparedModel>model,DensityCoordinatesPtr layout,std::vector<Index>silent,std::vector<TensorSpec>specifications)
     :DensityPlan(model->full->context,std::move(layout),owners(model->full)),model_(std::move(model)),silent_(std::move(silent)),specifications_(std::move(specifications)),compact_(false){
        global_.size=coordinates->size;for(const auto&spec:specifications_){compact_=compact_||spec.batch->size<coordinates->dimension*coordinates->dimension;if(spec.work.columns){for(auto slot:spec.batch->slots)global_.entries+=(*spec.work.columns)[slot%spec.batch->local->size];}else global_.entries+=spec.work.entries*coordinates->size/std::max(1.,spec.work.size);global_.norm+=spec.work.norm;global_.frequency=std::max(global_.frequency,spec.work.frequency);global_.timed=global_.timed||spec.work.timed;global_.diagonal=global_.diagonal&&spec.work.diagonal;}
        specification_bytes_=sizeof(*this)+specifications_.capacity()*sizeof(TensorSpec)
            +silent_.capacity()*sizeof(Index)+ownership_terms.capacity()*sizeof(Expr);
        for(const auto& spec:specifications_){
            specification_bytes_+=spec.silent.capacity()*sizeof(Index);
            if(spec.groups)for(const auto& group:*spec.groups)specification_bytes_+=sparse_metadata_bytes(group);
            if(spec.modes)specification_bytes_+=sparse_metadata_bytes(*spec.modes);
            if(spec.work.columns)specification_bytes_+=spec.work.columns->capacity()*sizeof(std::size_t);
            if(spec.full_work.columns)specification_bytes_+=spec.full_work.columns->capacity()*sizeof(std::size_t);
        }
    }
    Array apply_impl(const Array&value,const Options&options)override{
        std::vector<std::string>candidates{"restricted","tensor-full"};if(compact_)candidates.insert(candidates.begin()+1,"tensor-restricted");double best=std::numeric_limits<double>::infinity();for(const auto&name:candidates){double amount=cost(name,value,options);if(amount<best){best=amount;selected_=name;}}
        auto flow=prepare(selected_);Array result;if(selected_=="tensor-full"){auto full=coordinates->unpack(*context->runtime,value).view(coordinates->dimension*coordinates->dimension,value.cols);result=coordinates->pack_columns(*context->runtime,flow->apply(full,options));}else result=flow->apply(value,options);previous_[selected_]=std::make_tuple(options.start,options.duration,options.rtol,options.atol,options.max_step);return result;
    }
    std::vector<std::size_t>propagation_dimensions()const override{auto it=flows_.find(selected_);return it==flows_.end()?std::vector<std::size_t>{coordinates->size}:it->second->propagation_dimensions();}
    std::map<std::string,std::size_t>diagnostics()const override{auto found=flows_.find(selected_);return found==flows_.end()?std::map<std::string,std::size_t>{}:found->second->diagnostics();}
    std::string strategy()const override{return selected_;}
    void retained_kernels(std::vector<std::shared_ptr<Kernel>>& output)const override{
        output.push_back(model_->full);for(const auto& component:model_->components)output.push_back(component.kernel);
    }
    void retained_models(std::vector<std::shared_ptr<PreparedModel>>& output)const override{output.push_back(model_);}
    std::size_t storage_bytes()const override{
        std::size_t result=specification_bytes_;
        for(const auto&spec:specifications_)result+=spec.batch->storage_bytes();
        for(const auto&[name,flow]:flows_)result+=flow->storage_bytes();
        return result;
    }
};
} // namespace

std::shared_ptr<LinearFlow> density_feed(const std::shared_ptr<Runtime>&runtime,std::size_t size,const structure::SparseModes&modes){std::lock_guard lock(runtime->mutex);return feed_forward(runtime,size,modes);}
Array DensityPlan::matrix_impl(const Options&options){
    auto&rt=*context->runtime;std::size_t dim=coordinates->size,workspace=checked_area(coordinates->dimension,coordinates->dimension),batch=std::max<std::size_t>(1,8192/std::max<std::size_t>(1,workspace));checked_area(dim,dim);std::vector<Array>outputs;
    for(std::size_t start=0;start<dim;start+=batch){auto count=std::min(batch,dim-start);std::vector<Index>indices;for(std::size_t i=0;i<count;++i)indices.push_back(start+i*(dim+1));auto identity=runtime_ops::placed(rt,{runtime_ops::full(rt,count,1,1.)},{rt.indices(indices)},dim,count);outputs.push_back(apply(identity,options));}return runtime_ops::join_columns(rt,dim,outputs);
}

static std::shared_ptr<DensityPlan>prepare_density_uncached(std::shared_ptr<PreparedModel>model,DensityCoordinatesPtr coordinates,const std::vector<Index>&silent){
    auto&rt=*model->full->context->runtime;std::lock_guard lock(rt.mutex);if(model->components.empty())return std::make_shared<BasicDensityPlan>(model->full,std::move(coordinates),silent);
    if(!coordinates->restricted()){
        std::vector<std::shared_ptr<DensityPlan>>flows;for(const auto&component:model->components){std::vector<Index>selected;for(std::size_t i=0;i<component.channel_ids.size();++i)if(std::find(silent.begin(),silent.end(),Index(component.channel_ids[i]))!=silent.end())selected.push_back(i);flows.push_back(std::make_shared<LocalDensityPlan>(coordinates,component.kernel,component.axes,std::move(selected)));}return flows.size()==1?flows.front():std::make_shared<ProductDensityPlan>(std::move(flows));
    }
    auto item=rt.fp32?8:16;if(!coordinates->size||static_cast<long double>(coordinates->size)*coordinates->size*item<=4096)return std::make_shared<BasicDensityPlan>(model->full,std::move(coordinates),silent);
    std::vector<TensorSpec>specifications;
    for(const auto&component:model->components){TensorSpec spec;spec.component=component;for(std::size_t i=0;i<component.channel_ids.size();++i)if(std::find(silent.begin(),silent.end(),Index(component.channel_ids[i]))!=silent.end())spec.silent.push_back(i);spec.batch=RestrictedDensityBatch::analyze(coordinates,component.axes,component.kernel->space);if(!spec.batch)return std::make_shared<BasicDensityPlan>(model->full,std::move(coordinates),silent);auto d=component.kernel->space.numeric_dim();
        for(const auto&pattern:spec.batch->patterns)if(pattern.size()!=d*d){std::vector<algebra::Coordinate>pairs;for(auto i:pattern)pairs.emplace_back(i%d,i/d);auto support=structure::finite_relation(std::move(pairs));auto closed=effective_density_coordinates(component.kernel->space,component.kernel->coherent,component.kernel->channels,support,spec.silent);if(!closed->restricted()||!(*closed->support()==*support))return std::make_shared<BasicDensityPlan>(model->full,std::move(coordinates),silent);}
        if(component.kernel->verified_hamiltonian())spec.groups=component.kernel->sparse_modes();if(spec.groups)spec.modes=density_modes(*spec.groups,spec.batch->local,spec.silent);spec.work=density_work(spec.groups,spec.batch->local,spec.silent,spec.modes);spec.full_work=density_work(spec.groups,density_coordinates(component.kernel->space),spec.silent,spec.batch->local->restricted()?std::optional<SparseModes>{}:spec.modes);specifications.push_back(std::move(spec));
    }
    return std::make_shared<ChoiceDensityPlan>(std::move(model),std::move(coordinates),silent,std::move(specifications));
}
struct DensityPlanCache : std::enable_shared_from_this<DensityPlanCache> {
    struct Entry {
        std::shared_ptr<Kernel> kernel;
        std::weak_ptr<PreparedModel> model;
        bool tensor;
        DensityCoordinatesPtr coordinates;
        std::vector<Index> silent;
        std::shared_ptr<DensityPlan> plan;
        std::size_t bytes=0;
        std::vector<const Kernel*> kernels;
        std::vector<const PreparedModel*> models;
        std::size_t metadata_bytes()const noexcept{
            return sizeof(*this)+silent.capacity()*sizeof(Index)
                +kernels.capacity()*sizeof(const Kernel*)+models.capacity()*sizeof(const PreparedModel*);
        }
    };
    struct KernelStorage {std::weak_ptr<Kernel> owner;std::size_t references=0,bytes=0;StorageSubscription subscription;};
    struct ModelStorage {std::weak_ptr<PreparedModel> owner;std::size_t references=0,bytes=0;StorageSubscription subscription;};
    std::deque<Entry> entries;
    std::map<const Kernel*,KernelStorage> kernels;
    std::map<const PreparedModel*,ModelStorage> models;
    std::size_t bytes=0;
    void release(const Entry& entry)noexcept{
        for(auto* pointer:entry.kernels){auto it=kernels.find(pointer);if(it!=kernels.end()&&!--it->second.references){bytes-=it->second.bytes;kernels.erase(it);}}
        for(auto* pointer:entry.models){auto it=models.find(pointer);if(it!=models.end()&&!--it->second.references){bytes-=it->second.bytes;models.erase(it);}}
    }
    void trim(){
        while(!entries.empty()&&(entries.size()>32||bytes>256u*1024*1024)) {
            auto plan=entries.front().plan;bytes-=entries.front().bytes;release(entries.front());entries.pop_front();
            if(std::none_of(entries.begin(),entries.end(),[&](const Entry& e){return e.plan==plan;}))plan->cache_.reset();
        }
    }
    void kernel_changed(const Kernel* kernel,std::size_t cost)noexcept{
        auto it=kernels.find(kernel);if(it==kernels.end()||it->second.bytes==cost)return;
        bytes-=it->second.bytes;it->second.bytes=cost;bytes+=cost;trim();
    }
    void model_changed(const PreparedModel* model,std::size_t cost)noexcept{
        auto it=models.find(model);if(it==models.end()||it->second.bytes==cost)return;
        bytes-=it->second.bytes;it->second.bytes=cost;bytes+=cost;trim();
    }
    void retain(Entry& entry){
        std::vector<std::shared_ptr<Kernel>> held{entry.kernel};entry.plan->retained_kernels(held);
        std::sort(held.begin(),held.end());held.erase(std::unique(held.begin(),held.end()),held.end());
        auto weak=weak_from_this();
        for(const auto& kernel:held){
            const auto* pointer=kernel.get();entry.kernels.push_back(pointer);
            auto [it,inserted]=kernels.try_emplace(pointer);
            ++it->second.references;
            if(inserted){
                it->second.owner=kernel;
                it->second.bytes=kernel->storage_bytes();bytes+=it->second.bytes;
                it->second.subscription=kernel->observe_storage([weak,pointer](std::size_t cost)noexcept{
                    if(auto cache=weak.lock())cache->kernel_changed(pointer,cost);
                });
                kernel_changed(pointer,kernel->storage_bytes());
            }
        }
        std::vector<std::shared_ptr<PreparedModel>> held_models;entry.plan->retained_models(held_models);
        std::sort(held_models.begin(),held_models.end());held_models.erase(std::unique(held_models.begin(),held_models.end()),held_models.end());
        for(const auto& model:held_models){
            const auto* pointer=model.get();entry.models.push_back(pointer);
            auto [it,inserted]=models.try_emplace(pointer);
            ++it->second.references;
            if(inserted){
                it->second.owner=model;std::weak_ptr<PreparedModel> owner=model;
                it->second.bytes=model->metadata_bytes();bytes+=it->second.bytes;
                it->second.subscription=model->observe_storage([weak,owner,pointer](std::size_t)noexcept{
                    if(auto cache=weak.lock())if(auto model=owner.lock())cache->model_changed(pointer,model->metadata_bytes());
                });
                model_changed(pointer,model->metadata_bytes());
            }
        }
    }
    void put(Entry entry){
        try {
            retain(entry);
            entry.bytes=entry.plan->storage_bytes()+entry.metadata_bytes()+entry.coordinates->storage_bytes();
            auto plan=entry.plan;const auto cost=entry.bytes,metadata=entry.metadata_bytes();
            entries.push_back(std::move(entry));bytes+=cost;
            plan->cached_bytes_=cost;plan->cache_metadata_bytes_=metadata;plan->cache_=shared_from_this();
        }catch(...){release(entry);throw;}
        trim();
    }
    void update(DensityPlan* plan,std::size_t cost){
        for(auto& entry:entries)if(entry.plan.get()==plan){bytes-=entry.bytes;entry.bytes=cost;bytes+=cost;}
        trim();
    }
    // Explicit diagnostics may also observe geometry prepared independently of
    // a numerical action. Ordinary lookups never walk retained plan storage.
    void refresh(){
        bytes=0;
        for(auto& [pointer,entry]:kernels){if(auto owner=entry.owner.lock())entry.bytes=owner->storage_bytes();bytes+=entry.bytes;}
        for(auto& [pointer,entry]:models){if(auto owner=entry.owner.lock())entry.bytes=owner->metadata_bytes();bytes+=entry.bytes;}
        for(auto& entry:entries){entry.bytes=entry.plan->storage_bytes()+entry.metadata_bytes()+entry.coordinates->storage_bytes();entry.plan->cached_bytes_=entry.bytes;entry.plan->cache_metadata_bytes_=entry.metadata_bytes();bytes+=entry.bytes;}
        trim();
    }
};
void DensityPlan::update_storage(){
    auto cache=cache_.lock();if(!cache)return;
    const auto bytes=storage_bytes()+cache_metadata_bytes_+coordinates->storage_bytes();
    if(bytes==cached_bytes_)return;
    cached_bytes_=bytes;cache->update(this,bytes);
}
Array DensityPlan::apply(const Array& value,const Options& options){
    auto owner=context.lock();ContextTransaction transaction(*owner,ownership_terms);
    try{auto result=apply_impl(value,options);update_storage();return result;}
    catch(...){update_storage();throw;}
}
Array DensityPlan::matrix(const Options& options){
    auto owner=context.lock();ContextTransaction transaction(*owner,ownership_terms);
    try{auto result=matrix_impl(options);update_storage();return result;}
    catch(...){update_storage();throw;}
}
std::pair<std::size_t,std::size_t> density_cache_info(const std::shared_ptr<Context>&context,bool refresh){
    std::lock_guard lock(context->runtime->mutex);
    if(!context->density_plans)return {0,0};
    if(refresh)context->density_plans->refresh();
    return {context->density_plans->entries.size(),context->density_plans->bytes};
}
static bool reusable(const std::shared_ptr<Kernel>& kernel){
    for(const auto* group:{&kernel->coherent,&kernel->channels}) for(const auto& e:*group)
        if(e->owns_callback||e->has_resident)return false;
    return true;
}
std::shared_ptr<DensityPlan>prepare_density(std::shared_ptr<Kernel>kernel,DensityCoordinatesPtr coordinates,const std::vector<Index>&silent){
    auto context=kernel->context.lock();ContextTransaction transaction(*context,kernel->coherent,kernel->channels);
    bool cacheable=reusable(kernel);
    if(cacheable){
        if(!context->density_plans)context->density_plans=std::make_shared<DensityPlanCache>();
        for(const auto&e:context->density_plans->entries)if(!e.tensor&&e.kernel==kernel&&e.silent==silent&&*e.coordinates==*coordinates)return e.plan;
    }
    auto result=std::make_shared<BasicDensityPlan>(kernel,coordinates,silent);
    if(cacheable)context->density_plans->put({kernel,{},false,coordinates,silent,result});
    return result;
}
std::shared_ptr<DensityPlan>prepare_density(std::shared_ptr<PreparedModel>model,DensityCoordinatesPtr coordinates,const std::vector<Index>&silent){
    auto context=model->full->context.lock();ContextTransaction transaction(*context,model->full->coherent,model->full->channels);
    if(model->components.empty())return prepare_density(model->full,std::move(coordinates),silent);
    bool cacheable=reusable(model->full);
    if(cacheable){
        if(!context->density_plans)context->density_plans=std::make_shared<DensityPlanCache>();
        for(const auto&e:context->density_plans->entries)if(e.tensor&&e.model.lock()==model&&e.silent==silent&&*e.coordinates==*coordinates)return e.plan;
    }
    auto result=prepare_density_uncached(model,coordinates,silent);
    if(cacheable)context->density_plans->put({model->full,model,true,coordinates,silent,result});
    return result;
}
std::shared_ptr<DensityPlan>prepare_density(std::shared_ptr<PreparedModel>model,CoordinatePtr positions,const std::vector<Index>&silent){auto coordinates=density_coordinates(model->full->space,std::move(positions));return prepare_density(std::move(model),std::move(coordinates),silent);}
} // namespace hb::execution
