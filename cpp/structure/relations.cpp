#include "structure/relations.hpp"
#include "structure/scalar_proof.hpp"
#include "algebra/placement.hpp"
#include <algorithm>
#include <iterator>
#include <deque>
#include <limits>
#include <mutex>
#include <set>
#include <unordered_map>
#include <unordered_set>

namespace hb::algebra {
namespace {
std::vector<Coordinate> canonical_relation(std::vector<Coordinate> values) {
    if(!std::is_sorted(values.begin(),values.end()))std::sort(values.begin(),values.end());
    values.erase(std::unique(values.begin(),values.end()),values.end());
    return values;
}
std::size_t relation_hash(bool unknown,const std::vector<Coordinate>& entries) {
    std::size_t result=unknown?0x6f3de269u:0x8d12a67bu;
    for(const auto& [i,j]:entries) {
        result^=i+0x9e3779b9u+(result<<6)+(result>>2);
        result^=j+0x9e3779b9u+(result<<6)+(result>>2);
    }
    return result;
}
}
CoordinateRelation::CoordinateRelation(bool full):unknown(full),hash_(relation_hash(full,entries)) {}
CoordinateRelation::CoordinateRelation(std::vector<Coordinate> values)
    :unknown(false),entries(canonical_relation(std::move(values))),hash_(relation_hash(false,entries)) {}
bool CoordinateRelation::operator==(const CoordinateRelation& other) const {
    return this==&other || (hash_==other.hash_ && unknown==other.unknown && entries==other.entries);
}
}

namespace hb::structure {
using namespace algebra;
namespace {
bool full(const RelationPtr& p) { return !p || p->unknown; }
bool empty(const RelationPtr& p) { return p && !p->unknown && p->entries.empty(); }
bool product_exceeds(Index a,Index b,Index limit) { return a && b>limit/a; }
Index numeric_index(const BigInt& i) { return checked_size(i,"coordinate index"); }
RelationPtr rectangle(const std::vector<Index>& rows,const std::vector<Index>& columns,Index limit) {
    if(product_exceeds(rows.size(),columns.size(),limit)) return unknown_relation();
    std::vector<Coordinate> result; result.reserve(rows.size()*columns.size());
    for(auto i:rows) for(auto j:columns) result.emplace_back(i,j);
    return finite_relation(std::move(result),limit);
}
std::vector<Index> range(Index n) { std::vector<Index> a(n); for(Index i=0;i<n;++i)a[i]=i; return a; }
std::vector<Coordinate> materialized(const RelationPtr& p,Index rows,Index columns,Index limit) {
    if(!full(p)) return p->entries;
    if(product_exceeds(rows,columns,limit)) throw Unproved("coordinate rectangle exceeds budget");
    std::vector<Coordinate> result; result.reserve(rows*columns);
    for(Index i=0;i<rows;++i) for(Index j=0;j<columns;++j) result.emplace_back(i,j);
    return result;
}
Index combined_index(Index i,const Space& first,const Space& second,const Space& target,bool tensor) {
    if(target.is_unit()) return i;
    if((tensor?factors(first):sectors(first)).empty()) return i;
    auto parts=tensor?factors(first):sectors(first), more=tensor?factors(second):sectors(second);
    parts.insert(parts.end(),more.begin(),more.end());
    if(parts==(tensor?factors(target):sectors(target))) return i;
    Coordinates labels;
    if(tensor) {
        Index d=second.numeric_dim(); labels=coordinate_at(first,i/d);
        auto right=coordinate_at(second,i%d); labels.insert(labels.end(),right.begin(),right.end());
    } else if(i<first.numeric_dim()) labels=coordinate_at(first,i);
    else labels=coordinate_at(second,i-first.numeric_dim());
    return numeric_index(coordinate_index(target,std::move(labels)));
}
Index lifted_index(Index local,Index spectator,const std::vector<Index>& dims,
                   const std::vector<Index>& axes,const std::vector<Index>& rest) {
    std::vector<Index> digits(dims.size());
    for(auto k=axes.rbegin();k!=axes.rend();++k){digits[*k]=local%dims[*k];local/=dims[*k];}
    for(auto k=rest.rbegin();k!=rest.rend();++k){digits[*k]=spectator%dims[*k];spectator/=dims[*k];}
    Index value=0;for(Index k=0;k<dims.size();++k)value=value*dims[k]+digits[k];
    return value;
}
struct CacheEntry { std::weak_ptr<const Expression> owner; RelationPtr value; Index bytes; };
std::mutex support_mutex;
std::unordered_map<std::uint64_t,CacheEntry> support_cache;
Index support_bytes=0;
constexpr Index cache_bytes=16u<<20;
RelationPtr lookup(const Expr& expr) {
    std::lock_guard<std::mutex> lock(support_mutex);
    auto it=support_cache.find(expr->id);
    if(it==support_cache.end()) return {};
    if(it->second.owner.expired()){support_bytes-=it->second.bytes;support_cache.erase(it);return {};}
    return it->second.value;
}
void remember(const Expr& expr,const RelationPtr& p) {
    Index bytes=sizeof(CacheEntry)+p->entries.size()*sizeof(Coordinate);
    if(bytes>cache_bytes)return;
    std::lock_guard<std::mutex> lock(support_mutex);
    if(support_cache.size()>=512 || support_bytes+bytes>cache_bytes){support_cache.clear();support_bytes=0;}
    auto [it,inserted]=support_cache.emplace(expr->id,CacheEntry{expr,p,bytes});
    if(inserted)support_bytes+=bytes;
}
class SupportReader {
    Index limit;
    ProofBudget budget;
    std::unordered_map<std::uint64_t,RelationPtr> saved;
    Index retained=0;
    RelationPtr visit(const Expr& node) {
        budget.spend();
        const auto& op=node->operation;
        Index rows=node->target.numeric_dim(),columns=node->source.numeric_dim();
        const auto& args=node->children;
        if(op=="buffer"){
            auto proof=node->leaf?node->leaf->support():RelationPtr{};
            return full(proof)||proof->entries.size()>limit?unknown_relation():proof;
        }
        if(op=="zero")return empty_relation();
        if(op=="scalar")return node->value==std::complex<double>{}?empty_relation():finite_relation({{0,0}});
        if(node->scalar() && !node->timed && op!="numeric_scalar") {
            // Frozen constant arithmetic keeps its mathematical DAG. Only
            // the shared exact proof may turn that DAG into strict zero.
            try {return exact_constant(node,budget)?unknown_relation():empty_relation();}
            catch(const Unproved&) {}
            catch(const std::domain_error&) {return unknown_relation();}
        }
        if(op=="basis")return finite_relation({{numeric_index(node->integer),0}});
        if(op=="identity"){
            if(rows>limit)return unknown_relation();
            std::vector<Coordinate> out;out.reserve(rows);for(Index i=0;i<rows;++i)out.emplace_back(i,i);
            return finite_relation(std::move(out),limit);
        }
        if(op=="include" || op=="indices"){
            if(columns>limit)return unknown_relation();
            std::vector<Coordinate> out;out.reserve(columns);
            if(op=="include"){Index first=numeric_index(node->integer);for(Index j=0;j<columns;++j)out.emplace_back(first+j,j);}
            else if(!node->indices.empty()){for(Index j=0;j<node->indices.size();++j)out.emplace_back(node->indices[j],j);}
            else {auto positions=inclusion_indices(node->source,node->target);for(Index j=0;j<positions.size();++j)out.emplace_back(positions[j],j);}
            return finite_relation(std::move(out),limit);
        }
        if(op=="csr"){
            auto leaf=std::dynamic_pointer_cast<const SparseLeaf>(node->leaf);
            if(!leaf || leaf->values.size()>limit)return unknown_relation();
            std::vector<Coordinate> out;out.reserve(leaf->values.size());
            for(Index i=0;i<rows;++i)for(Index k=leaf->offsets[i];k<leaf->offsets[i+1];++k)
                if(leaf->values[k]!=std::complex<double>{})out.emplace_back(i,leaf->columns[k]);
            return finite_relation(std::move(out),limit);
        }
        if(op=="array"){
            auto leaf=std::dynamic_pointer_cast<const DenseLeaf>(node->leaf);
            if(!leaf || leaf->values.size()>limit)return unknown_relation();
            // The conservative full relation is already represented by
            // unknown_relation. Do not allocate, sort, hash and retain every
            // coordinate when a declared host matrix has no exact zeros.
            // This inspects immutable host literals, never computed storage.
            if(!leaf->values.empty() && std::none_of(leaf->values.begin(),leaf->values.end(),[](auto value){return value==ScalarValue{};}))
                return unknown_relation();
            std::vector<Coordinate> out;
            // Generate canonical row order directly; the declared dense values
            // are column-major, but the relation must not need an O(nnz log nnz)
            // sort to recover its canonical coordinate order.
            for(Index row=0;row<rows;++row)for(Index col=0;col<columns;++col)
                if(leaf->values[row+rows*col]!=ScalarValue{})out.emplace_back(row,col);
            return finite_relation(std::move(out),limit);
        }
        if(op=="dag")return adjoint_relation(read(args[0]));
        if(op=="scale")return empty(read(args[0]))?empty_relation():read(args[1]);
        if(op=="add"){
            std::vector<Expr> pending=args;std::set<Coordinate> out;
            std::unordered_set<std::uint64_t> visited;
            while(!pending.empty()){
                auto term=pending.back();pending.pop_back();
                if(!visited.insert(term->id).second)continue;
                budget.spend();
                if(term->operation=="add"){pending.insert(pending.end(),term->children.begin(),term->children.end());continue;}
                auto proof=read(term);if(full(proof))return unknown_relation();
                budget.spend(proof->entries.size());out.insert(proof->entries.begin(),proof->entries.end());
                if(out.size()>limit)return unknown_relation();
            }
            return finite_relation({out.begin(),out.end()},limit);
        }
        if(op=="compose")return compose_relation(read(args[0]),read(args[1]),rows,args[0]->source.numeric_dim(),columns,limit);
        if(op=="power"){
            if(node->integer<0 || node->integer>4096)return unknown_relation();
            auto exponent=node->integer.convert_to<unsigned>();
            if(!exponent){std::vector<Coordinate> out;if(rows>limit)return unknown_relation();for(Index i=0;i<rows;++i)out.emplace_back(i,i);return finite_relation(std::move(out),limit);}
            auto base=read(args[0]);RelationPtr result;
            while(exponent){if(exponent&1)result=result?compose_relation(result,base,rows,rows,rows,limit):base;exponent>>=1;if(exponent)base=compose_relation(base,base,rows,rows,rows,limit);}
            return result;
        }
        if(op=="tensor" || op=="sum" || op=="stack_kets" || op=="stack_bras"){
            bool tensor=op=="tensor";auto a=read(args[0]),b=read(args[1]);
            if(tensor&&(empty(a)||empty(b)))return empty_relation();
            Index ar=args[0]->target.numeric_dim(),ac=args[0]->source.numeric_dim(),br=args[1]->target.numeric_dim(),bc=args[1]->source.numeric_dim();
            if(full(a)&&product_exceeds(ar,ac,limit))return unknown_relation();
            if(full(b)&&product_exceeds(br,bc,limit))return unknown_relation();
            Index na=full(a)?ar*ac:a->entries.size(),nb=full(b)?br*bc:b->entries.size();
            if(tensor?product_exceeds(na,nb,limit):(na>limit||nb>limit-na))return unknown_relation();
            auto left=materialized(a,ar,ac,limit),right=materialized(b,br,bc,limit);
            std::vector<Coordinate> out;out.reserve(tensor?na*nb:na+nb);
            if(tensor){for(const auto&[i,j]:left)for(const auto&[k,l]:right)out.emplace_back(i*br+k,j*bc+l);}
            else{out=std::move(left);for(const auto&[i,j]:right)out.emplace_back(i+(op=="stack_bras"?0:ar),j+(op=="stack_kets"?0:ac));}
            std::map<Index,Index> row_cache,col_cache;
            for(auto&[i,j]:out){auto r=row_cache.find(i);if(r==row_cache.end())r=row_cache.emplace(i,combined_index(i,args[0]->target,args[1]->target,node->target,tensor)).first;auto c=col_cache.find(j);if(c==col_cache.end())c=col_cache.emplace(j,combined_index(j,args[0]->source,args[1]->source,node->source,tensor)).first;i=r->second;j=c->second;}
            return finite_relation(std::move(out),limit);
        }
        if(op=="lift"){
            auto local=read(args[0]);if(empty(local))return empty_relation();
            Index dim=args[0]->source.numeric_dim(),count=rows/dim;
            if(full(local)&&product_exceeds(dim,dim,limit))return unknown_relation();
            Index entries=full(local)?dim*dim:local->entries.size();
            if(product_exceeds(entries,count,limit))return unknown_relation();
            std::vector<Index> dims,rest;auto leaves=factors(node->source);
            for(Index i=0;i<leaves.size();++i){dims.push_back(leaves[i].numeric_dim());if(std::find(node->indices.begin(),node->indices.end(),i)==node->indices.end())rest.push_back(i);}
            std::vector<Coordinate> out;out.reserve(entries*count);
            for(const auto&[i,j]:materialized(local,dim,dim,limit))for(Index k=0;k<count;++k)out.emplace_back(lifted_index(i,k,dims,node->indices,rest),lifted_index(j,k,dims,node->indices,rest));
            return finite_relation(std::move(out),limit);
        }
        if(node->scalar()){
            if(op=="mul"||op=="div")return empty(read(args[0]))||(op=="mul"&&empty(read(args[1])))?empty_relation():unknown_relation();
            if(op=="neg"||op=="conj")return read(args[0]);
        }
        return unknown_relation();
    }
public:
    explicit SupportReader(Index maximum):limit(maximum){budget.entries=maximum;budget.work=maximum>std::numeric_limits<Index>::max()/4?std::numeric_limits<Index>::max():4*maximum;}
    RelationPtr read(const Expr& expression){
        auto known=saved.find(expression->id);if(known!=saved.end())return known->second;
        if(limit==coordinate_capacity)if(auto value=lookup(expression))return value;
        ProofFrame frame(budget);
        auto result=visit(expression);
        Index rows=expression->target.numeric_dim(),cols=expression->source.numeric_dim();
        if(!full(result)&&!product_exceeds(rows,cols,limit)&&result->entries.size()==rows*cols)result=unknown_relation();
        const auto cost=std::max<Index>(1,result->entries.size());
        if(cost<=32768-retained&&saved.size()<1024){saved.emplace(expression->id,result);retained+=cost;}
        if(limit==coordinate_capacity)remember(expression,result);return result;
    }
};
struct UnionFind {
    std::map<Index,Index> parent,size;
    Index root(Index v){auto [it,created]=parent.emplace(v,v);if(created)size[v]=1;while(it->second!=v){it->second=parent[it->second];v=it->second;it=parent.find(v);}return v;}
    void join(Index a,Index b){a=root(a);b=root(b);if(a==b)return;if(size[a]<size[b])std::swap(a,b);parent[b]=a;size[a]+=size[b];size.erase(b);}
};
Adjacency adjacency(const std::map<Index,std::set<Index>>& source){Adjacency result;for(const auto&[i,rows]:source)result[i]={rows.begin(),rows.end()};return result;}
const std::vector<Index>& destinations(const Adjacency& relation,Index i){static const std::vector<Index> none;auto found=relation.find(i);return found==relation.end()?none:found->second;}
} // namespace

RelationPtr unknown_relation(){static const auto result=std::make_shared<const Relation>(true);return result;}
RelationPtr empty_relation(){static const auto result=std::make_shared<const Relation>(false);return result;}
RelationPtr finite_relation(std::vector<Coordinate> entries,Index limit){if(entries.empty())return empty_relation();if(entries.size()>limit)return unknown_relation();return std::make_shared<const Relation>(std::move(entries));}
RelationPtr union_relation(const RelationPtr&a,const RelationPtr&b,Index limit){if(full(a)||full(b))return unknown_relation();std::vector<Coordinate> out;out.reserve(std::min(limit,a->entries.size()+b->entries.size()));std::set_union(a->entries.begin(),a->entries.end(),b->entries.begin(),b->entries.end(),std::back_inserter(out));return finite_relation(std::move(out),limit);}
RelationPtr intersect_relation(const RelationPtr&a,const RelationPtr&b){if(full(a))return b;if(full(b)||a==b||*a==*b)return a;std::vector<Coordinate> out;std::set_intersection(a->entries.begin(),a->entries.end(),b->entries.begin(),b->entries.end(),std::back_inserter(out));if(out.size()==a->entries.size())return a;if(out.size()==b->entries.size())return b;return finite_relation(std::move(out));}
RelationPtr adjoint_relation(const RelationPtr&p){if(full(p))return unknown_relation();std::vector<Coordinate> out;out.reserve(p->entries.size());for(const auto&[i,j]:p->entries)out.emplace_back(j,i);return finite_relation(std::move(out));}
RelationPtr hermitian_relation(const RelationPtr& input) {
    if(full(input))return unknown_relation();
    struct Entry { RelationPtr input,result;std::size_t bytes; };
    static std::mutex mutex;
    static std::deque<Entry> cache;
    static std::size_t retained=0;
    {
        std::lock_guard lock(mutex);
        for(const auto& entry:cache)if(entry.input==input||*entry.input==*input)return entry.result;
    }
    auto dual=adjoint_relation(input);
    auto result=*dual==*input?input:union_relation(input,dual);
    const auto bytes=sizeof(Entry)+2*sizeof(Relation)+(input->entries.capacity()+result->entries.capacity())*sizeof(Coordinate);
    constexpr std::size_t budget=16u<<20;
    if(bytes<=budget){
        std::lock_guard lock(mutex);
        while(!cache.empty()&&(cache.size()>=128||retained+bytes>budget)){
            retained-=cache.front().bytes;cache.pop_front();
        }
        cache.push_back({input,result,bytes});retained+=bytes;
    }
    return result;
}
RelationPtr compose_relation(const RelationPtr&a,const RelationPtr&b,Index rows,Index,Index columns,Index limit){
    if(empty(a)||empty(b))return empty_relation();if(full(a)&&full(b))return unknown_relation();
    if(full(a)){std::set<Index> cols;for(const auto&[i,j]:b->entries)cols.insert(j);if(cols.size()==columns||product_exceeds(rows,cols.size(),limit))return unknown_relation();return rectangle(range(rows),{cols.begin(),cols.end()},limit);}
    if(full(b)){std::set<Index> rr;for(const auto&[i,j]:a->entries)rr.insert(i);if(rr.size()==rows||product_exceeds(rr.size(),columns,limit))return unknown_relation();return rectangle({rr.begin(),rr.end()},range(columns),limit);}
    std::map<Index,std::vector<Index>> by_row;for(const auto&[k,j]:b->entries)by_row[k].push_back(j);
    std::set<Coordinate> result;Index work=0;
    for(const auto&[i,k]:a->entries){auto it=by_row.find(k);if(it==by_row.end())continue;work+=it->second.size();if(work>4*limit)return unknown_relation();for(auto j:it->second)result.emplace(i,j);if(result.size()>limit)return unknown_relation();}
    if(!product_exceeds(rows,columns,limit)&&result.size()==rows*columns)return unknown_relation();
    return finite_relation({result.begin(),result.end()},limit);
}
RelationPtr expression_support(const Expr& expression,Index limit){
    try{return SupportReader(limit).read(resolve_ambient(expression));}catch(const Unproved&){return unknown_relation();}catch(const std::overflow_error&){return unknown_relation();}
}
RelationPtr projector_relation(const RelationPtr&p,Index dimension){if(full(p))return unknown_relation();std::set<Index> rows;for(const auto&[i,j]:p->entries)rows.insert(i);if(rows.size()==dimension)return unknown_relation();return rectangle({rows.begin(),rows.end()},{rows.begin(),rows.end()},coordinate_capacity);}
RelationPtr kraus_relation(const std::vector<Expr>&amplitudes,const RelationPtr&input){auto result=empty_relation();for(const auto&e:amplitudes){auto relation=expression_support(e);Index rows=e->target.numeric_dim(),cols=e->source.numeric_dim();auto left=compose_relation(relation,input,rows,cols,cols);auto branch=compose_relation(left,adjoint_relation(relation),rows,cols,rows);result=union_relation(result,branch);if(full(result))return result;}return result;}
RelationPtr traced_relation(const Expr&expression,const Space&kept,const Space&discarded,bool pure){
    auto proof=expression_support(expression);if(pure)proof=projector_relation(proof,expression->target.numeric_dim());if(full(proof))return unknown_relation();
    std::map<Index,std::pair<Index,Index>> cache;
    auto split=[&](Index index){auto it=cache.find(index);if(it!=cache.end())return it->second;auto labels=coordinate_at(expression->target,index);Coordinates a,b;for(const auto&pair:labels){if(std::binary_search(kept.identities().begin(),kept.identities().end(),pair.first))a.push_back(pair);if(std::binary_search(discarded.identities().begin(),discarded.identities().end(),pair.first))b.push_back(pair);}auto result=std::make_pair(numeric_index(coordinate_index(kept,std::move(a))),numeric_index(coordinate_index(discarded,std::move(b))));cache.emplace(index,result);return result;};
    std::vector<Coordinate> result;for(const auto&[i,j]:proof->entries){auto a=split(i),b=split(j);if(a.second==b.second)result.emplace_back(a.first,b.first);}return finite_relation(std::move(result));
}
static GeneratorRelationsPtr compute_generator_relations(const std::vector<Expr>&coherent,const std::vector<Expr>&channels){
    auto result=std::make_shared<GeneratorRelations>();std::map<Index,std::set<Index>> drift;Index work=0,entries=0;
    for(const auto&expr:coherent){auto p=expression_support(expr);if(full(p))return {};work+=p->entries.size();if(work>4*coordinate_capacity)return {};for(const auto&[i,j]:p->entries)if(i!=j)entries+=drift[j].insert(i).second;if(entries>coordinate_capacity)return {};}
    for(const auto&expr:channels){auto p=expression_support(expr);if(full(p))return {};entries+=p->entries.size();work+=p->entries.size();if(entries>coordinate_capacity||work>4*coordinate_capacity)return {};std::map<Index,std::set<Index>> output,input;for(const auto&[i,j]:p->entries){output[j].insert(i);input[i].insert(j);}for(const auto&[row,sources]:input){if(product_exceeds(sources.size(),sources.size(),4*coordinate_capacity-work))return {};work+=sources.size()*sources.size();for(auto col:sources)for(auto target:sources)if(col!=target)entries+=drift[col].insert(target).second;if(entries>coordinate_capacity)return {};}result->channels.push_back(adjacency(output));}
    result->drift=adjacency(drift);result->entries=entries;Index edges=0;for(const auto&[i,j]:result->drift)edges+=j.size();
    if(8*edges+2*(entries-edges)>coordinate_capacity)return result;
    UnionFind groups;for(const auto&[i,targets]:result->drift)for(auto j:targets)groups.join(i,j);
    for(const auto&[vertex,parent]:groups.parent){Index root=groups.root(vertex);result->component_of[vertex]=root;result->members[root].push_back(vertex);}
    for(const auto&channel:result->channels){std::map<Index,std::set<Index>> coarse;for(const auto&[i,targets]:channel){Index source=result->component_of.count(i)?result->component_of.at(i):i;for(auto j:targets)coarse[source].insert(result->component_of.count(j)?result->component_of.at(j):j);}result->component_channels.push_back(adjacency(coarse));}
    result->components_known=true;return result;
}
namespace {
struct GeneratorRelationCache : std::enable_shared_from_this<GeneratorRelationCache> {
    struct Entry {
        std::vector<std::uint64_t> coherent,channels;
        std::vector<std::weak_ptr<const Expression>> owners;
        GeneratorRelationsPtr value;
        std::size_t base_bytes,bytes;
    };
    std::mutex mutex;
    std::deque<Entry> cache;
    std::size_t retained=0;
    void trim(){
        while(!cache.empty()&&(cache.size()>64||retained>16u*1024*1024)){
            retained-=cache.front().bytes;cache.pop_front();
        }
    }
    void changed(const GeneratorRelations* value,std::size_t additional){
        std::lock_guard lock(mutex);
        for(auto& entry:cache)if(entry.value.get()==value){
            retained-=entry.bytes;entry.bytes=entry.base_bytes+additional;retained+=entry.bytes;trim();return;
        }
    }
};
}
GeneratorRelationsPtr generator_relations(const std::vector<Expr>& coherent,const std::vector<Expr>& channels) {
    static const auto pool=std::make_shared<GeneratorRelationCache>();
    auto& cache=pool->cache;auto& retained=pool->retained;
    std::vector<std::uint64_t> h,l;
    std::vector<std::weak_ptr<const Expression>> owners;
    for(const auto& e:coherent){h.push_back(e->id);owners.emplace_back(e);}
    for(const auto& e:channels){l.push_back(e->id);owners.emplace_back(e);}
    {
        std::lock_guard lock(pool->mutex);
        for(auto it=cache.begin();it!=cache.end();) {
            bool expired=false;for(const auto& owner:it->owners) expired=expired||owner.expired();
            if(expired){retained-=it->bytes;it=cache.erase(it);continue;}
            if(it->coherent==h&&it->channels==l) return it->value;
            ++it;
        }
    }
    auto value=compute_generator_relations(coherent,channels);
    std::size_t bytes=128+(h.size()+l.size())*32+(value?value->entries*64:0);
    if(bytes<=16u*1024*1024) {
        std::lock_guard lock(pool->mutex);
        if(value){
            std::weak_ptr<GeneratorRelationCache> owner=pool;
            const auto* pointer=value.get();
            value->closure_storage_changed=[owner,pointer](std::size_t size){if(auto pool=owner.lock())pool->changed(pointer,size);};
        }
        cache.push_back({std::move(h),std::move(l),std::move(owners),value,bytes,bytes});retained+=bytes;pool->trim();
    }
    return value;
}
RelationPtr density_closure(const GeneratorRelationsPtr&r,const RelationPtr&initial,Index dimension,const std::vector<Index>&silent){
    if(full(initial)||!r||!r->components_known)return unknown_relation();if(empty(initial))return empty_relation();
    auto component=[&](Index i){auto found=r->component_of.find(i);return found==r->component_of.end()?i:found->second;};
    auto size=[&](Index i){auto found=r->members.find(i);return found==r->members.end()?Index(1):found->second.size();};
    std::set<Coordinate> reached;for(const auto&[i,j]:initial->entries)reached.emplace(component(i),component(j));
    std::vector<Coordinate> pending(reached.begin(),reached.end());Index retained=0,work=initial->entries.size();
    const Index full_size=product_exceeds(dimension,dimension,std::numeric_limits<Index>::max())?std::numeric_limits<Index>::max():dimension*dimension;
    for(const auto&[i,j]:reached){if(product_exceeds(size(i),size(j),coordinate_capacity-retained))return unknown_relation();retained+=size(i)*size(j);}
    if(retained>=full_size)return unknown_relation();
    while(!pending.empty()){auto[i,j]=pending.back();pending.pop_back();for(Index channel=0;channel<r->component_channels.size();++channel){if(std::find(silent.begin(),silent.end(),channel)!=silent.end())continue;const auto&a=destinations(r->component_channels[channel],i),&b=destinations(r->component_channels[channel],j);if(product_exceeds(a.size(),b.size(),4*coordinate_capacity-work))return unknown_relation();work+=1+a.size()*b.size();if(work>4*coordinate_capacity)return unknown_relation();for(auto k:a)for(auto l:b)if(reached.emplace(k,l).second){if(product_exceeds(size(k),size(l),coordinate_capacity-retained))return unknown_relation();retained+=size(k)*size(l);if(retained>=full_size)return unknown_relation();pending.emplace_back(k,l);}}}
    std::vector<Coordinate> result;result.reserve(retained);for(const auto&[i,j]:reached){auto a=r->members.find(i),b=r->members.find(j);const std::vector<Index> singleton_a{i},singleton_b{j};const auto&aa=a==r->members.end()?singleton_a:a->second;const auto&bb=b==r->members.end()?singleton_b:b->second;for(auto k:aa)for(auto l:bb)result.emplace_back(k,l);}return finite_relation(std::move(result));
}
namespace {
template<class RelationAt>
RelationPtr amplitude_reachability(Index dimension,const RelationPtr&initial,std::size_t count,RelationAt relation){
    if(full(initial)||initial->entries.size()>=dimension)return unknown_relation();std::set<Index> reached;for(const auto&[i,j]:initial->entries)reached.insert(i);std::vector<Index> pending(reached.begin(),reached.end());Index work=0;
    while(!pending.empty()){Index i=pending.back();pending.pop_back();for(std::size_t k=0;k<count;++k){const auto&targets=destinations(relation(k),i);work+=1+targets.size();if(work>4*coordinate_capacity)return unknown_relation();for(auto j:targets)if(reached.insert(j).second)pending.push_back(j);if(reached.size()>=dimension)return unknown_relation();}}
    std::vector<Coordinate> result;result.reserve(reached.size());for(auto i:reached)result.emplace_back(i,0);return finite_relation(std::move(result));
}
}
RelationPtr amplitude_closure(Index dimension,const RelationPtr&initial,const std::vector<Adjacency>&relations){
    return amplitude_reachability(dimension,initial,relations.size(),[&](std::size_t k)->const Adjacency&{return relations[k];});
}
RelationPtr amplitude_closure(const GeneratorRelationsPtr&r,Index dimension,const RelationPtr&initial){
    if(!r||full(initial)||initial->entries.size()>=dimension)return unknown_relation();
    {
        std::lock_guard lock(r->closure_mutex);
        for(const auto& entry:r->amplitude_closures)
            if(entry.dimension==dimension&&(entry.input==initial||*entry.input==*initial))return entry.result;
    }
    auto result=amplitude_reachability(dimension,initial,r->channels.size()+1,
        [&](std::size_t k)->const Adjacency&{return k?r->channels[k-1]:r->drift;});
    const auto cost=sizeof(GeneratorRelations::AmplitudeClosure)
        +(initial->entries.capacity()+result->entries.capacity())*sizeof(Coordinate);
    constexpr std::size_t limit=1u<<20;
    if(cost<=limit){
        std::lock_guard lock(r->closure_mutex);
        for(const auto& entry:r->amplitude_closures)
            if(entry.dimension==dimension&&(entry.input==initial||*entry.input==*initial))return entry.result;
        while(!r->amplitude_closures.empty()&&(r->amplitude_closures.size()>=32||r->closure_bytes+cost>limit)){
            r->closure_bytes-=r->amplitude_closures.front().bytes;r->amplitude_closures.erase(r->amplitude_closures.begin());
        }
        r->amplitude_closures.push_back({dimension,initial,result,cost});r->closure_bytes+=cost;
        auto retained=[&]{return r->closure_bytes+(r->amplitude_closures.capacity()-r->amplitude_closures.size())*sizeof(GeneratorRelations::AmplitudeClosure);};
        while(!r->amplitude_closures.empty()&&retained()>limit){
            r->closure_bytes-=r->amplitude_closures.front().bytes;r->amplitude_closures.erase(r->amplitude_closures.begin());
        }
        if(r->closure_storage_changed)r->closure_storage_changed(retained());
    }
    return result;
}
std::vector<std::vector<Index>> support_components(const std::vector<std::vector<Index>>&supports){UnionFind uf;for(const auto&axes:supports)if(!axes.empty()){uf.root(axes[0]);for(auto i:axes)uf.join(axes[0],i);}std::map<Index,std::vector<Index>> groups;for(const auto&[i,p]:uf.parent)groups[uf.root(i)].push_back(i);std::vector<std::vector<Index>> result;for(auto&[i,rows]:groups)result.push_back(std::move(rows));std::sort(result.begin(),result.end());return result;}
} // namespace hb::structure
