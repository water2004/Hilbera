#include "structure/sparse.hpp"
#include <algorithm>
#include <unordered_map>
#include <type_traits>

namespace hb::structure {
using namespace algebra;
namespace {
template<class T> bool nonzero(const T& z) { return z!=T(0); }
template<> bool nonzero(const ExactComplex& z) { return bool(z); }
template<class T> T conj(const T& z) { return std::conj(z); }
template<> ExactComplex conj(const ExactComplex& z) { return z.conjugate(); }
template<class T> T literal_number(std::complex<double> z) { return T(z); }
template<class T> void charge(const T&,ProofBudget& b) { b.spend(); }
template<> void charge(const ExactComplex& z,ProofBudget& b) { b.spend(1+z.bit_size()/64);b.coefficient(z.bit_size()); }

template<class T> CoordinatesOf<T> adjoint(const CoordinatesOf<T>& entries) {
    CoordinatesOf<T> result;for(const auto&[ij,z]:entries)result.emplace(Coordinate{ij.second,ij.first},conj(z));return result;
}
template<class T> void accumulate(CoordinatesOf<T>& target,const CoordinatesOf<T>& source,const T& weight,ProofBudget& budget) {
    if(!nonzero(weight))return;
    for(const auto&[key,z]:source){charge(z,budget);auto found=target.find(key);T value=weight*z;if(found!=target.end())value+=found->second;if(nonzero(value))target[key]=std::move(value);else if(found!=target.end())target.erase(found);}
    budget.storage(target.size());
}
template<class T> CoordinatesOf<T> multiply(const CoordinatesOf<T>& left,const CoordinatesOf<T>&right,ProofBudget&budget) {
    std::map<Index,std::vector<std::pair<Index,T>>> rows;
    for(const auto&[ij,z]:right)rows[ij.first].emplace_back(ij.second,z);
    CoordinatesOf<T> result;
    for(const auto&[ik,a]:left){auto found=rows.find(ik.second);if(found==rows.end())continue;budget.spend(found->second.size());for(const auto&[j,b]:found->second){charge(a,budget);charge(b,budget);Coordinate key{ik.first,j};auto old=result.find(key);T value=a*b;if(old!=result.end())value+=old->second;if(nonzero(value))result[key]=std::move(value);else if(old!=result.end())result.erase(old);}budget.storage(result.size());}
    return result;
}
Index combine_index(Index index,const Space& a,const Space& b,const Space& target,bool tensor) {
    if(target.is_unit())return index;
    auto parts=tensor?factors(a):sectors(a),tail=tensor?factors(b):sectors(b);parts.insert(parts.end(),tail.begin(),tail.end());
    if(parts==(tensor?factors(target):sectors(target)))return index;
    Coordinates labels;
    if(tensor){Index dim=b.numeric_dim();labels=coordinate_at(a,index/dim);auto right=coordinate_at(b,index%dim);labels.insert(labels.end(),right.begin(),right.end());}
    else labels=index<a.numeric_dim()?coordinate_at(a,index):coordinate_at(b,index-a.numeric_dim());
    return checked_size(coordinate_index(target,std::move(labels)),"combined coordinate");
}
Index lift_index(Index local,Index other,const std::vector<Index>&dims,const std::vector<Index>&axes,const std::vector<Index>&spectators){std::vector<Index> digits(dims.size());for(auto it=axes.rbegin();it!=axes.rend();++it){digits[*it]=local%dims[*it];local/=dims[*it];}for(auto it=spectators.rbegin();it!=spectators.rend();++it){digits[*it]=other%dims[*it];other/=dims[*it];}Index result=0;for(Index i=0;i<dims.size();++i)result=result*dims[i]+digits[i];return result;}

template<class T> class Reader {
    ProofBudget& budget;
    const ScalarValueResolver& scalar;
    std::unordered_map<std::uint64_t,CoordinatesOf<T>> saved;
    std::size_t retained=0;
    T value(const Expr& e){if constexpr(std::is_same_v<T,ExactComplex>)return exact_constant(e,budget);else return scalar?scalar(e):evaluate_scalar(e);}
    CoordinatesOf<T> canonical(const Expr& e,CoordinatesOf<T> raw){
        const auto&a=e->children[0],&b=e->children[1];bool tensor=e->operation=="tensor";
        CoordinatesOf<T> result;std::map<Index,Index> row,col;
        for(const auto&[ij,z]:raw){auto i=row.find(ij.first);if(i==row.end())i=row.emplace(ij.first,combine_index(ij.first,a->target,b->target,e->target,tensor)).first;auto j=col.find(ij.second);if(j==col.end())j=col.emplace(ij.second,combine_index(ij.second,a->source,b->source,e->source,tensor)).first;result.emplace(Coordinate{i->second,j->second},z);}return result;
    }
    CoordinatesOf<T> visit(const Expr&e){
        budget.spend();const auto&op=e->operation;const auto&args=e->children;
        Index rows=e->target.numeric_dim(),cols=e->source.numeric_dim();
        if(op=="zero")return {};
        if(op=="identity"){budget.storage(rows);CoordinatesOf<T> out;for(Index i=0;i<rows;++i)out.emplace(Coordinate{i,i},T(1));return out;}
        if(op=="basis")return {{{checked_size(e->integer,"basis index"),0},T(1)}};
        if(op=="include"||op=="indices"){
            budget.storage(cols);CoordinatesOf<T> out;
            if(op=="include"){Index offset=checked_size(e->integer,"inclusion offset");for(Index i=0;i<cols;++i)out.emplace(Coordinate{offset+i,i},T(1));}
            else{auto indices=e->indices.empty()?inclusion_indices(e->source,e->target):e->indices;for(Index i=0;i<indices.size();++i)out.emplace(Coordinate{indices[i],i},T(1));}return out;
        }
        if(op=="csr"){
            auto leaf=std::dynamic_pointer_cast<const SparseLeaf>(e->leaf);if(!leaf)throw Unproved("unsupported sparse leaf");budget.storage(leaf->values.size());CoordinatesOf<T> out;
            for(Index i=0;i<rows;++i)for(Index k=leaf->offsets[i];k<leaf->offsets[i+1];++k){T z=literal_number<T>(leaf->values[k]);if(nonzero(z))out.emplace(Coordinate{i,leaf->columns[k]},std::move(z));}return out;
        }
        if(op=="array"){
            auto leaf=std::dynamic_pointer_cast<const DenseLeaf>(e->leaf);if(!leaf||leaf->values.size()>(128u<<20)/sizeof(std::complex<double>))throw Unproved("host coordinate scan budget exceeded");CoordinatesOf<T> out;
            for(Index k=0;k<leaf->values.size();++k)if(leaf->values[k]!=std::complex<double>{}){out.emplace(Coordinate{k%rows,k/rows},literal_number<T>(leaf->values[k]));budget.storage(out.size());}return out;
        }
        if(op=="dag")return adjoint(read(args[0]));
        if(op=="scale"){T weight=value(args[0]);if(!nonzero(weight))return {};auto out=read(args[1]);for(auto it=out.begin();it!=out.end();){charge(it->second,budget);it->second*=weight;if(!nonzero(it->second))it=out.erase(it);else ++it;}return out;}
        if(op=="add"){
            std::vector<Expr> pending{e};CoordinatesOf<T> result;
            while(!pending.empty()){auto term=pending.back();pending.pop_back();if(term->operation=="add"){pending.push_back(term->children[1]);pending.push_back(term->children[0]);}else accumulate(result,read(term),T(1),budget);}return result;
        }
        if(op=="compose")return multiply(read(args[0]),read(args[1]),budget);
        if(op=="tensor"){
            auto a=read(args[0]),b=read(args[1]);if(a.size()&&b.size()>budget.entries/a.size())throw Unproved("tensor coordinates exceed proof budget");CoordinatesOf<T> result;Index p=args[1]->target.numeric_dim(),q=args[1]->source.numeric_dim();
            for(const auto&[ij,x]:a)for(const auto&[kl,y]:b){budget.spend();T z=x*y;if(nonzero(z))result.emplace(Coordinate{ij.first*p+kl.first,ij.second*q+kl.second},std::move(z));}return canonical(e,std::move(result));
        }
        if(op=="sum"||op=="stack_kets"||op=="stack_bras"){
            auto a=read(args[0]),b=read(args[1]);budget.storage(a.size()+b.size());Index p=op=="stack_bras"?0:args[0]->target.numeric_dim(),q=op=="stack_kets"?0:args[0]->source.numeric_dim();for(const auto&[ij,z]:b)a.emplace(Coordinate{ij.first+p,ij.second+q},z);return canonical(e,std::move(a));
        }
        if(op=="lift"){
            auto local=read(args[0]);Index rest=rows/args[0]->source.numeric_dim();if(rest&&local.size()>budget.entries/rest)throw Unproved("lifted coordinates exceed proof budget");std::vector<Index> dims,spectators;auto leaves=factors(e->source);for(Index i=0;i<leaves.size();++i){dims.push_back(leaves[i].numeric_dim());if(std::find(e->indices.begin(),e->indices.end(),i)==e->indices.end())spectators.push_back(i);}CoordinatesOf<T> out;
            for(const auto&[ij,z]:local)for(Index k=0;k<rest;++k)out.emplace(Coordinate{lift_index(ij.first,k,dims,e->indices,spectators),lift_index(ij.second,k,dims,e->indices,spectators)},z);return out;
        }
        if(op=="power"){
            if(e->integer<0||e->integer>4096)throw Unproved("unsupported sparse power");auto power=e->integer.template convert_to<unsigned>();
            if(!power){budget.storage(rows);CoordinatesOf<T> out;for(Index i=0;i<rows;++i)out.emplace(Coordinate{i,i},T(1));return out;}
            auto base=read(args[0]);std::optional<CoordinatesOf<T>> result;
            while(power){if(power&1)result=result?multiply(*result,base,budget):base;power>>=1;if(power)base=multiply(base,base,budget);}return *result;
        }
        if(e->scalar()){T z=value(e);return nonzero(z)?CoordinatesOf<T>{{{0,0},z}}:CoordinatesOf<T>{};}
        throw Unproved("opaque coordinates have no host sparse proof");
    }
public:
    Reader(ProofBudget& b,const ScalarValueResolver&r):budget(b),scalar(r){}
    CoordinatesOf<T> read(const Expr&expression){
        auto account=[&](const CoordinatesOf<T>&entries){for(const auto&[ij,z]:entries){if constexpr(std::is_same_v<T,ExactComplex>)budget.coefficient(z.bit_size());else budget.coefficient(128);}budget.spend(entries.size());};
        auto known=saved.find(expression->id);
        if(known!=saved.end()){account(known->second);return known->second;}
        ProofFrame frame(budget);auto result=visit(expression);account(result);
        Index cost=std::max<Index>(1,result.size());
        if(cost<=32768-retained&&saved.size()<1024){account(result);saved.emplace(expression->id,result);retained+=cost;}
        return result;
    }
};
} // namespace
CSR csr_entries(Index rows,const SparseEntries&entries){if(rows>=std::size_t(std::numeric_limits<std::int64_t>::max())||entries.size()>std::size_t(std::numeric_limits<std::int64_t>::max()))throw std::overflow_error("CSR dimensions exceed the Runtime index range");CSR result;result.offsets.assign(rows+1,0);result.columns.reserve(entries.size());result.values.reserve(entries.size());for(const auto&[ij,z]:entries){if(ij.first>=rows)throw std::out_of_range("sparse coordinate exceeds row count");if(ij.second>std::size_t(std::numeric_limits<std::int64_t>::max()))throw std::overflow_error("CSR column exceeds the Runtime index range");++result.offsets[ij.first+1];result.columns.push_back(static_cast<std::int64_t>(ij.second));result.values.push_back(z);}for(Index i=0;i<rows;++i)result.offsets[i+1]+=result.offsets[i];return result;}
std::optional<SparseEntries> sparse_coordinates(const Expr&expr,const ScalarValueResolver&scalar,ProofBudget&budget){try{return Reader<std::complex<double>>(budget,scalar).read(expr);}catch(const Unproved&){return {};}catch(const UnsupportedScalar&){return {};}catch(const std::overflow_error&){return {};}}
std::optional<SparseEntries> sparse_coordinates(const Expr&expr,const ScalarValueResolver&scalar,Index limit){ProofBudget budget;budget.entries=limit;return sparse_coordinates(expr,scalar,budget);}
std::optional<ExactEntries> exact_coordinates(const Expr&expr,ProofBudget&budget){try{const ScalarValueResolver scalar;return Reader<ExactComplex>(budget,scalar).read(expr);}catch(const Unproved&){return {};}catch(const UnsupportedScalar&){return {};}catch(const std::overflow_error&){return {};}}
SparseEntries sparse_adjoint(const SparseEntries&e){return adjoint(e);}ExactEntries exact_adjoint(const ExactEntries&e){return adjoint(e);}
void sparse_accumulate(SparseEntries&a,const SparseEntries&b,std::complex<double>z){ProofBudget budget;accumulate(a,b,z,budget);}
void sparse_accumulate(SparseEntries&a,const SparseEntries&b,std::complex<double>z,ProofBudget&budget){accumulate(a,b,z,budget);}
void exact_accumulate(ExactEntries&a,const ExactEntries&b,const ExactComplex&z,ProofBudget&budget){accumulate(a,b,z,budget);}
SparseEntries sparse_multiply(const SparseEntries&a,const SparseEntries&b,Index limit){ProofBudget budget;budget.entries=limit;return multiply(a,b,budget);}ExactEntries exact_multiply(const ExactEntries&a,const ExactEntries&b,ProofBudget&budget){return multiply(a,b,budget);}
SparseEntries sparse_multiply(const SparseEntries&a,const SparseEntries&b,ProofBudget&budget){return multiply(a,b,budget);}
} // namespace hb::structure
