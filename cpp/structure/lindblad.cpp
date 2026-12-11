#include "structure/lindblad.hpp"
#include "algebra/placement.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <unordered_set>

namespace hb::structure {
using namespace algebra;
namespace {
template<class Map> constexpr std::size_t map_node_bytes()noexcept{
    return sizeof(typename Map::value_type)+4*sizeof(void*);
}
template<class Map> std::size_t map_storage(const Map& values)noexcept{
    // Include a head-node allowance for standard libraries that allocate it
    // separately. Per-node links are an estimate, never an omitted data array.
    return (values.size()+1)*map_node_bytes<Map>();
}
std::size_t integer_storage(const ExactInteger& value)noexcept{
    const auto capacity=value.backend().capacity();
    return capacity>ExactInteger::backend_type::internal_limb_count
        ?capacity*sizeof(boost::multiprecision::limb_type):0;
}
std::size_t rational_storage(const Rational& value)noexcept{
    return integer_storage(value.numerator())+integer_storage(value.denominator());
}
using OperatorModes=std::map<Rational,std::vector<std::pair<std::complex<double>,Expr>>>;
std::optional<OperatorModes> numerical_modes(const OperatorTerms&terms,const ScalarValueResolver&resolve){
    OperatorModes result;
    ModesResolver resolver;if(resolve)resolver=[&](const Expr&e)->std::optional<NumericModes>{if(e->timed)return {};return NumericModes{{Rational(0),resolve(e)}};};
    for(const auto&t:terms){auto modes=scalar_modes(t.coefficient,resolver);if(!modes)return {};for(const auto&[w,z]:*modes)if(z!=std::complex<double>{})result[w].push_back({z,t.action});}return result;
}
std::optional<SparseModes> lower_modes(const OperatorModes&modes,const ScalarValueResolver&scalar,ProofBudget*work=nullptr){
    ProofBudget own;auto&budget=work?*work:own;
    SparseModes result;Index stored=0;
    try{
        for(const auto&[w,terms]:modes){auto&entries=result[w];for(const auto&[z,expr]:terms){auto source=sparse_coordinates(expr,scalar,budget);if(!source)return {};sparse_accumulate(entries,*source,z,budget);}stored+=entries.size();budget.storage(stored);}
        return result;
    }catch(const Unproved&){return {};}
}
SparseModes numerical(const ExactSparseModes&modes){SparseModes result;for(const auto&[w,entries]:modes)for(const auto&[ij,z]:entries)result[w].emplace(ij,z.numeric());return result;}
std::vector<Index> digits(Index index,const std::vector<Index>&dims){std::vector<Index> result(dims.size());for(Index i=dims.size();i;--i){result[i-1]=index%dims[i-1];index/=dims[i-1];}return result;}
Index local_index(const std::vector<Index>&row,const std::vector<Index>&axes,const std::vector<Index>&dims){Index result=0;for(auto i:axes)result=result*dims[i]+row[i];return result;}
Space factor_space(const std::vector<Space>&leaves,const std::vector<Index>&axes){std::vector<Space> parts;for(auto i:axes)parts.push_back(leaves[i]);return tensor_product(parts);}
ExactComplex at(const ExactEntries&entries,Index i,Index j){auto found=entries.find({i,j});return found==entries.end()?ExactComplex{}:found->second;}
bool hermitian(const SparseModes&values,double tolerance){for(const auto&[w,entries]:values){auto other=values.find(-w);for(const auto&[ij,z]:entries){std::complex<double> partner;if(other!=values.end()){auto found=other->second.find({ij.second,ij.first});if(found!=other->second.end())partner=std::conj(found->second);}if(std::abs(z-partner)>tolerance*(1+std::abs(z)))return false;}}return true;}
}
std::optional<std::map<Rational,Expr>> operator_fourier(const Expr&expression,const ScalarValueResolver&resolve){
    try{
    auto terms=operator_terms(expression);auto modes=numerical_modes(terms,resolve);if(!modes)return {};
    std::map<Rational,Expr> result;
    for(const auto&[w,group]:*modes){
        Expr sum;
        for(const auto&[z,e]:group){auto term=make_expression("scale",{literal(z),e},e->source,e->target);sum=sum?binary_expression("add",sum,term):term;}
        if(sum)result.emplace(w,std::move(sum));
    }
    if(result.empty())result.emplace(Rational{},make_expression("zero",{},expression->source,expression->target));
    return result;
    }catch(const Unproved&){return {};}
}
LindbladAnalysis::LindbladAnalysis(Space system,std::vector<Expr>h,std::vector<Expr>l):space(std::move(system)),coherent(std::move(h)),channels(std::move(l)){
    AnalysisTimer timer{mutex_,counters_,"expression_analysis_ns",&retained_bytes_};
    bool split=factors(space).size()>1;groups.emplace_back();
    auto read=[&](const Expr&e){
        try{return operator_terms(e,split);}
        catch(const Unproved&){
            // Optional factor discovery may exhaust its budget on a large
            // sum. The general numerical model can retain the native action
            // intact, and needs only genuinely time-varying coefficients.
            return operator_terms(e,false);
        }
    };
    for(const auto&e:coherent){auto terms=read(e);groups[0].insert(groups[0].end(),terms.begin(),terms.end());}
    for(const auto&e:channels)groups.push_back(read(e));
    for(const auto&g:groups)for(const auto&t:g)timed=timed||t.coefficient->timed;
    std::size_t bytes=sizeof(*this)+(coherent.capacity()+channels.capacity())*sizeof(Expr)
        +groups.capacity()*sizeof(OperatorTerms)+map_storage(counters_);
    for(const auto&group:groups)bytes+=group.capacity()*sizeof(OperatorTerm);
    retained_bytes_.store(bytes,std::memory_order_relaxed);
}
void LindbladAnalysis::account_drift_storage()const noexcept{
    if(!drift_)return;
    std::size_t bytes=map_storage(*drift_);
    for(const auto&[frequency,terms]:*drift_){
        bytes+=rational_storage(frequency)+terms.capacity()*sizeof(WeightedExpression);
        for(const auto&[coefficient,expression]:terms)
            bytes+=rational_storage(coefficient.real)+rational_storage(coefficient.imag);
    }
    retained_bytes_.fetch_add(bytes,std::memory_order_relaxed);
}
void LindbladAnalysis::account_factor_storage()const noexcept{
    if(!factors_)return;
    std::size_t bytes=factors_->capacity()*sizeof(FactorModes);
    for(const auto&factor:*factors_){
        bytes+=factor.axes.capacity()*sizeof(Index)+map_storage(factor.modes);
        for(const auto&[frequency,entries]:factor.modes)
            bytes+=rational_storage(frequency)+map_storage(entries);
    }
    retained_bytes_.fetch_add(bytes,std::memory_order_relaxed);
}
std::optional<std::vector<OperatorModes>> LindbladAnalysis::modes(const ScalarValueResolver&resolve)const{
    std::vector<OperatorModes> result;for(const auto&group:groups){auto m=numerical_modes(group,resolve);if(!m)return {};result.push_back(std::move(*m));}return result;
}
std::optional<std::map<Rational,Expr>> LindbladAnalysis::drift_operators(const ScalarValueResolver& resolve)const{
    std::map<Rational,Expr> result;
    std::size_t work=0;
    auto append=[&](const Rational&w,std::complex<double> z,const Expr&e){
        if(++work>8192)throw Unproved("drift expression budget exceeded");
        auto term=make_expression("scale",{literal(z),e},e->source,e->target);
        auto found=result.find(w);
        if(found==result.end())result.emplace(w,std::move(term));
        else found->second=binary_expression("add",found->second,term);
    };
    try{
        if(auto exact=exact_drift_terms()){
            for(const auto&[w,group]:*exact)for(const auto&[z,e]:group)append(w,z.numeric(),e);
            return result;
        }
        auto values=modes(resolve);if(!values)return {};
        for(const auto&[w,terms]:(*values)[0])for(const auto&[z,e]:terms)append(w,std::complex<double>(0,-1)*z,e);
        for(std::size_t channel=1;channel<values->size();++channel){
            const auto&group=(*values)[channel];
            for(const auto&[w,left]:group)for(const auto&[v,right]:group)
                for(const auto&[a,e]:left)for(const auto&[b,f]:right)
                    append(w-v,-.5*a*std::conj(b),binary_expression("compose",adjoint_expression(f),e));
        }
        return result;
    }catch(const Unproved&){return {};}
}
std::optional<SparseEntries> LindbladAnalysis::constant_sparse_drift(const ScalarValueResolver& resolve)const{
    if(timed){
        auto values=exact_drift_modes();if(!values)return {};
        for(const auto&[w,e]:*values)if(w)return {};
        SparseEntries result;for(const auto&[w,e]:*values)for(const auto&[ij,z]:e)result.emplace(ij,z.numeric());
        return result;
    }
    auto values=sparse_modes(resolve);if(!values)return {};
    for(const auto&[w,e]:(*values)[0])if(w)return {};
    auto found=(*values)[0].find(Rational{});
    return found==(*values)[0].end()?SparseEntries{}:found->second;
}
std::optional<ExactSparseModes> LindbladAnalysis::exact_drift_modes()const{
    AnalysisTimer timer{mutex_,counters_,"exact_coordinate_proof_ns",&retained_bytes_};
    auto terms=exact_drift_terms();if(!terms)return {};ProofBudget budget;budget.entries=coordinate_capacity/4;ExactSparseModes result;Index stored=0;
    try{for(const auto&[w,group]:*terms){auto&entries=result[w];for(const auto&[z,e]:group){auto source=exact_coordinates(e,budget);if(!source)return {};exact_accumulate(entries,*source,z,budget);}stored+=entries.size();budget.storage(stored);}for(auto it=result.begin();it!=result.end();)if(it->second.empty())it=result.erase(it);else ++it;return result;}catch(const Unproved&){return {};}
}
std::optional<std::vector<FactorModes>> LindbladAnalysis::factor_modes()const{
    std::lock_guard<std::recursive_mutex> lock(mutex_);if(factors_read_)return factors_;factors_read_=true;
    AnalysisTimer timer{mutex_,counters_,"factor_proof_ns",&retained_bytes_};
    auto leaves=factors(space);if(leaves.size()<2)return {};
    auto terms=exact_drift_terms();if(!terms)return {};
    try{
        struct LocalTerm{Rational frequency;ExactComplex coefficient;TensorAction action;};std::vector<LocalTerm> local;std::vector<std::vector<Index>> supports;
        for(Index i=0;i<leaves.size();++i)supports.push_back({i});
        for(const auto&[w,group]:*terms)for(const auto&[z,expr]:group){auto action=tensor_action(expr);supports.push_back(action.axes);local.push_back({w,z,std::move(action)});}
        auto components=support_components(supports);
        if(components.size()>1){
            ProofBudget budget;budget.entries=coordinate_capacity/4;std::vector<FactorModes> result;std::vector<ExactSparseModes> exact(components.size());
            for(const auto&axes:components)result.push_back({axes,factor_space(leaves,axes),{}});
            for(const auto&t:local){Index group=0;if(!t.action.axes.empty()){for(;group<components.size();++group)if(std::includes(components[group].begin(),components[group].end(),t.action.axes.begin(),t.action.axes.end()))break;if(group==components.size())throw Unproved("local drift factor mismatch");}
                Expr expression;
                if(t.action.axes.empty())expression=identity_expression(result[group].space);
                else{std::vector<Index> axes;for(auto i:t.action.axes)axes.push_back(std::find(components[group].begin(),components[group].end(),i)-components[group].begin());expression=tensor_lift(t.action.expression,result[group].space,axes);}
                auto coordinates=exact_coordinates(expression,budget);if(!coordinates)throw Unproved("local drift coordinates unavailable");exact_accumulate(exact[group][t.frequency],*coordinates,t.coefficient,budget);
            }
            std::vector<FactorModes> nonzero;
            for(Index i=0;i<result.size();++i){
                for(auto it=exact[i].begin();it!=exact[i].end();)if(it->second.empty())it=exact[i].erase(it);else ++it;
                if(exact[i].empty())continue;
                // Removing one untouched spectator is not the end of the
                // factor proof. Complementary local selectors can disappear
                // only after their exact losses are added. Refine this local
                // exact relation before preparing a larger numerical factor.
                if(result[i].axes.size()>1){
                    std::vector<Expr> coherent_local;
                    for(const auto&term:groups[0]){
                        auto action=tensor_action(term.action);
                        if(!std::includes(result[i].axes.begin(),result[i].axes.end(),action.axes.begin(),action.axes.end()))continue;
                        if(action.axes.empty())coherent_local.push_back(identity_expression(result[i].space));
                        else{std::vector<Index>axes;for(auto axis:action.axes)axes.push_back(std::find(result[i].axes.begin(),result[i].axes.end(),axis)-result[i].axes.begin());coherent_local.push_back(tensor_lift(action.expression,result[i].space,axes));}
                    }
                    if(auto refined=factorized_modes(result[i].space,exact[i],coherent_local)){
                        for(auto&part:*refined){for(auto&axis:part.axes)axis=result[i].axes[axis];nonzero.push_back(std::move(part));}
                        continue;
                    }
                }
                result[i].modes=numerical(exact[i]);nonzero.push_back(std::move(result[i]));
            }
            factors_=std::move(nonzero);account_factor_storage();return factors_;
        }
        // Conditional selectors and other nonlocal symbolic products may still
        // have a separable exact sum. Only this bounded fallback expands them.
        // Preserve each declared local Hamiltonian's scalar phase when a
        // channel selector proof needs coordinate fallback. Factor total loss
        // first, then attach the already local coherent terms. The final full
        // G fallback remains available for coordinate-defined Hamiltonians.
        std::vector<Expr> local_h;
        for(const auto&term:groups[0])if(term.action->operation!="zero")local_h.push_back(term.action);
        // A common record can couple the support of several losses before
        // complementary selectors have been added. Sum those terms on each
        // Hamiltonian component and its spectators, not on the joint system.
        auto grouped_loss=[&]() -> std::optional<std::vector<FactorModes>> {
            std::vector<std::vector<Index>> coherent_supports;
            std::vector<TensorAction> h_actions;
            for(const auto& expression:local_h){
                h_actions.push_back(tensor_action(expression));
                if(!h_actions.back().axes.empty())coherent_supports.push_back(h_actions.back().axes);
            }
            const auto anchors=support_components(coherent_supports);
            if(anchors.size()<2)return {};
            const auto spectators=anchors.size();
            std::vector<Index> owners(leaves.size(),spectators);
            for(Index i=0;i<anchors.size();++i)for(auto axis:anchors[i])owners[axis]=i;
            std::vector<std::set<Index>> selected(anchors.size()+1);
            std::vector<std::vector<const LocalTerm*>> grouped(selected.size());
            for(const auto& term:local){
                auto group=spectators;
                for(auto axis:term.action.axes){
                    if(owners[axis]==spectators)continue;
                    if(group!=spectators&&group!=owners[axis])return {};
                    group=owners[axis];
                }
                if(term.action.axes.empty())group=0;
                selected[group].insert(term.action.axes.begin(),term.action.axes.end());
                grouped[group].push_back(&term);
            }
            ProofBudget budget;budget.entries=coordinate_capacity/4;
            std::vector<FactorModes> result;
            std::set<Index> occupied;
            for(Index i=0;i<grouped.size();++i){
                if(grouped[i].empty())continue;
                std::vector<Index> axes(selected[i].begin(),selected[i].end());
                if(axes.empty())axes=anchors.front();
                auto part=factor_space(leaves,axes);
                const auto lift=[&](const TensorAction& action){
                    if(action.axes.empty())return identity_expression(part);
                    std::vector<Index> positions;
                    for(auto axis:action.axes)positions.push_back(std::lower_bound(axes.begin(),axes.end(),axis)-axes.begin());
                    return tensor_lift(action.expression,part,positions);
                };
                ExactSparseModes exact;
                for(const auto* term:grouped[i]){
                    auto source=exact_coordinates(lift(term->action),budget);
                    if(!source)return {};
                    exact_accumulate(exact[term->frequency],*source,term->coefficient,budget);
                }
                for(auto it=exact.begin();it!=exact.end();)if(it->second.empty())it=exact.erase(it);else ++it;
                if(exact.empty())continue;
                std::vector<Expr> h;
                for(const auto& action:h_actions){
                    if(!action.axes.empty()&&std::includes(axes.begin(),axes.end(),action.axes.begin(),action.axes.end()))
                        h.push_back(lift(action));
                }
                auto refined=factorized_modes(part,exact,h);
                if(!refined)refined=std::vector<FactorModes>{{{},part,numerical(exact)}};
                for(auto& factor:*refined){
                    if(factor.axes.empty())factor.axes=axes;
                    else for(auto& axis:factor.axes)axis=axes[axis];
                    for(auto axis:factor.axes)if(!occupied.insert(axis).second)return {};
                    result.push_back(std::move(factor));
                }
            }
            if(result.size()<2)return {};
            std::sort(result.begin(),result.end(),[](const FactorModes& a,const FactorModes& b){return a.axes<b.axes;});
            return result;
        };
        try {
            if(auto grouped=grouped_loss()){
                factors_=std::move(grouped);account_factor_storage();return factors_;
            }
        }catch(const Unproved&){}
        LindbladAnalysis loss(space,{},channels);
        auto loss_values=loss.exact_drift_modes();
        if(loss_values){
            auto separated=factorized_modes(space,*loss_values,local_h);
            if(separated){
                bool valid=true;
                ProofBudget local_budget;local_budget.entries=coordinate_capacity/4;
                for(const auto&term:groups[0]){
                    auto action=tensor_action(term.action);
                    if(action.axes.size()==leaves.size()){valid=false;break;}
                    auto coefficients=exact_scalar_modes(term.coefficient,local_budget);if(!coefficients){valid=false;break;}
                    Index group=0;
                    if(action.axes.empty()){
                        if(separated->empty())separated->push_back({{0},leaves[0],{}});
                    }else{
                        for(;group<separated->size();++group)if(std::includes((*separated)[group].axes.begin(),(*separated)[group].axes.end(),action.axes.begin(),action.axes.end()))break;
                        if(group==separated->size()){
                            for(const auto&part:*separated)for(auto axis:action.axes)if(std::find(part.axes.begin(),part.axes.end(),axis)!=part.axes.end())valid=false;
                            if(!valid)break;
                            separated->push_back({action.axes,factor_space(leaves,action.axes),{}});
                        }
                    }
                    auto&part=(*separated)[group];Expr local;
                    if(action.axes.empty())local=identity_expression(part.space);
                    else{std::vector<Index>axes;for(auto axis:action.axes)axes.push_back(std::find(part.axes.begin(),part.axes.end(),axis)-part.axes.begin());local=tensor_lift(action.expression,part.space,axes);}
                    auto entries=exact_coordinates(local,local_budget);if(!entries){valid=false;break;}
                    for(const auto&[w,z]:*coefficients){SparseEntries numbers;for(const auto&[ij,a]:*entries){auto value=ExactComplex(std::complex<double>(0,-1))*z*a;local_budget.coefficient(value.bit_size());numbers.emplace(ij,value.numeric());}sparse_accumulate(part.modes[w],numbers,1.,local_budget);}
                    std::size_t retained=0;for(const auto&factor:*separated)for(const auto&[w,values]:factor.modes){local_budget.spend();retained+=values.size();}local_budget.storage(retained);
                }
                if(valid){std::sort(separated->begin(),separated->end(),[](const FactorModes&a,const FactorModes&b){return a.axes<b.axes;});factors_=std::move(separated);account_factor_storage();return factors_;}
            }
        }
        auto full=exact_drift_modes();if(!full)return {};factors_=factorized_modes(space,*full,local_h);account_factor_storage();return factors_;
    }catch(const Unproved&){return {};}
}
std::optional<std::vector<SparseModes>> LindbladAnalysis::sparse_modes(const ScalarValueResolver&resolve)const{
    AnalysisTimer timer{mutex_,counters_,"numeric_sparse_preparation_ns",&retained_bytes_};
    auto coefficients=modes(resolve);if(!coefficients)return {};std::vector<SparseModes> amplitudes;Index stored=0;ProofBudget budget;
    try{for(const auto&group:*coefficients){auto values=lower_modes(group,resolve,&budget);if(!values)return {};for(const auto&[w,e]:*values)stored+=e.size();budget.storage(stored);amplitudes.push_back(std::move(*values));}
        SparseModes drift;for(const auto&[w,e]:amplitudes[0])sparse_accumulate(drift[w],e,{0,-1},budget);
        Index pairs=0;for(Index channel=1;channel<amplitudes.size();++channel){const auto&group=amplitudes[channel];pairs+=group.size()*group.size();if(pairs>8192)return {};SparseModes adjoints;for(const auto&[w,e]:group)adjoints.emplace(w,sparse_adjoint(e));for(const auto&[w,a]:group)for(const auto&[v,b]:adjoints)sparse_accumulate(drift[w-v],sparse_multiply(b,a,budget),-.5,budget);}
        for(auto it=drift.begin();it!=drift.end();)if(it->second.empty())it=drift.erase(it);else ++it;
        amplitudes.insert(amplitudes.begin(),std::move(drift));return amplitudes;
    }catch(const Unproved&){return {};}
}
double LindbladAnalysis::max_frequency(const ScalarValueResolver&resolve)const{
    Rational maximum;for(Index i=0;i<groups.size();++i){auto modes=numerical_modes(groups[i],resolve);if(!modes||modes->empty())continue;Rational width;if(i==0){for(const auto&[w,g]:*modes){Rational a=w<Rational(0)?-w:w;if(a>width)width=a;}}else width=modes->rbegin()->first-modes->begin()->first;if(width>maximum)maximum=width;}return maximum.real64();
}
bool LindbladAnalysis::verified_hamiltonian(double epsilon,const ScalarValueResolver&resolve)const{
    auto modes=numerical_modes(groups[0],resolve);double tolerance=std::max(1e-12,16*epsilon);
    if(modes){
        std::map<std::vector<Index>,OperatorModes> local;
        for(const auto&[w,terms]:*modes)for(const auto&[z,e]:terms){auto action=tensor_action(e);local[action.axes][w].push_back({z,action.expression});}
        bool verified=true;for(const auto&[axes,g]:local){auto coordinates=lower_modes(g,resolve);if(!coordinates||!hermitian(*coordinates,tolerance)){verified=false;break;}}
        if(verified)return true;
        auto full=lower_modes(*modes,resolve);if(!full)return false;if(!hermitian(*full,tolerance))throw std::invalid_argument("the total Hamiltonian must be Hermitian");return true;
    }
    // Unknown callbacks stay dynamic. Real envelopes with statically Hermitian
    // local actions have a cheap sufficient all-time certificate.
    Expr complete;
    for(const auto&e:coherent)complete=complete?binary_expression("add",complete,e):e;
    if(!complete)return true;
    // A real envelope can multiply a Hermitian sum whose individual matrix
    // units are not Hermitian. Group equal symbolic envelopes before proof.
    for(const auto&term:operator_terms(complete,false)){
        if(!scalar_is_real(term.coefficient))return false;
        auto action=tensor_action(term.action);auto entries=sparse_coordinates(action.expression,resolve);if(!entries)return false;SparseModes fixed{{Rational(0),*entries}};if(!hermitian(fixed,tolerance))return false;
    }
    return true;
}

bool LindbladAnalysis::exact_hermitian_hamiltonian() const {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if(exact_hermitian_)return *exact_hermitian_;
    AnalysisTimer timer{mutex_,counters_,"exact_hermitian_proof_ns",&retained_bytes_};
    exact_hermitian_=false;
    try {
        ProofBudget budget;
        Expr complete;
        for(const auto& e:coherent) {
            budget.spend();
            complete=complete?binary_expression("add",complete,e):e;
        }
        if(!complete){exact_hermitian_=true;return true;}

        // Reuse the real-scalar rules, but strengthen their integer-power
        // premise here: an exponent rounded to an integer by numerical scalar
        // evaluation is not a proof that a real base has a real power.
        std::unordered_set<std::uint64_t> checked;
        std::function<bool(const Expr&)> exact_powers=[&](const Expr& scalar) {
            if(checked.count(scalar->id))return true;
            ProofFrame frame(budget);budget.spend();
            if(scalar->operation=="pow") {
                const auto exponent=exact_constant(scalar->children.at(1),budget);
                if(exponent.imag||!exponent.real.integer())return false;
            }
            for(const auto& child:scalar->children)if(!exact_powers(child))return false;
            budget.storage(checked.size()+1);checked.insert(scalar->id);return true;
        };

        // Equal symbolic envelopes are grouped first. Their complete constant
        // actions may be Hermitian even when individual matrix units are not.
        // Tensor identity spectators are removed by the existing exact tensor
        // analysis; Hermiticity of each local action proves its full extension.
        for(const auto& term:operator_terms(complete,false)) {
            if(!exact_powers(term.coefficient)||!scalar_is_real(term.coefficient))return false;
            const auto action=tensor_action(term.action).expression;
            if(action->source!=action->target)return false;
            const auto entries=exact_coordinates(action,budget);
            if(!entries)return false;
            for(const auto& [ij,value]:*entries) {
                budget.spend();
                const auto partner=entries->find({ij.second,ij.first});
                if(partner==entries->end()||value!=partner->second.conjugate())return false;
            }
        }
        exact_hermitian_=true;
    } catch(const Unproved&) {
    } catch(const UnsupportedScalar&) {
    } catch(const std::overflow_error&) {
    } catch(const std::domain_error&) {
    }
    return *exact_hermitian_;
}

std::map<std::string,std::uint64_t> LindbladAnalysis::diagnostics()const{
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    auto result=counters_;
    std::unordered_set<std::uint64_t>visited;
    std::unordered_set<const LeafData*>leaves;
    std::vector<Expr>pending=coherent;pending.insert(pending.end(),channels.begin(),channels.end());
    std::size_t nodes=0,metadata=0,host_values=0;
    while(!pending.empty()){
        auto node=std::move(pending.back());pending.pop_back();if(!visited.insert(node->id).second)continue;
        ++nodes;metadata+=sizeof(Expression)+node->children.capacity()*sizeof(Expr)+node->indices.capacity()*sizeof(Index)+(node->frequency.bit_size()+7)/8;
        pending.insert(pending.end(),node->children.begin(),node->children.end());
        if(node->leaf&&leaves.insert(node->leaf.get()).second){
            if(auto dense=std::dynamic_pointer_cast<const DenseLeaf>(node->leaf))host_values+=dense->values.size();
            if(auto sparse=std::dynamic_pointer_cast<const SparseLeaf>(node->leaf)){host_values+=sparse->values.size();metadata+=(sparse->columns.capacity()+sparse->offsets.capacity())*sizeof(Index);}
        }
    }
    result["expression_nodes"]=nodes;result["expression_metadata_bytes_estimate"]=metadata;result["host_leaf_values"]=host_values;
    std::size_t terms=0,bits=0,proof_bytes=0,entries=0;
    if(drift_)for(const auto&[w,group]:*drift_){bits+=w.bit_size();for(const auto&[z,e]:group){++terms;bits+=z.bit_size();}}
    proof_bytes=(bits+7)/8+terms*(sizeof(WeightedExpression)+64);
    if(factors_)for(const auto&factor:*factors_)for(const auto&[w,values]:factor.modes){entries+=values.size();proof_bytes+=values.size()*(sizeof(Coordinate)+sizeof(std::complex<double>)+40);}
    result["exact_drift_terms"]=terms;result["exact_coefficient_bits"]=bits;result["factor_sparse_entries"]=entries;result["proof_metadata_bytes_estimate"]=proof_bytes;
    result["exact_drift_cached"]=drift_read_;result["factor_proof_cached"]=factors_read_;
    result["analysis_metadata_bytes_estimate"]=storage_bytes();
    return result;
}

std::optional<std::vector<FactorModes>> factorized_modes(const Space&space,const ExactSparseModes&values,const std::vector<Expr>&coherent){
    try{
    auto leaves=factors(space);if(leaves.size()<2)return {};if(values.empty())return std::vector<FactorModes>{};Index dimension=space.numeric_dim();
    ProofBudget budget;budget.entries=coordinate_capacity/4;std::vector<Index> dims;for(const auto&leaf:leaves)dims.push_back(leaf.numeric_dim());
    if(dimension>budget.entries/leaves.size())return {};std::vector<std::vector<Index>> supports;for(Index i=0;i<leaves.size();++i)supports.push_back({i});for(const auto&e:coherent)if(e->operation!="zero"){auto local=tensor_action(e);if(local.axes.size()<leaves.size())supports.push_back(std::move(local.axes));}
    Index stored=dimension*leaves.size();std::map<Index,std::vector<Index>> cache;auto coordinates=[&](Index i)->const std::vector<Index>&{auto it=cache.find(i);if(it==cache.end())it=cache.emplace(i,digits(i,dims)).first;return it->second;};
    for(const auto&[w,e]:values){stored+=e.size();if(stored>budget.entries)return {};for(const auto&[ij,z]:e)if(ij.first!=ij.second){const auto&a=coordinates(ij.first),&b=coordinates(ij.second);std::vector<Index> changed;for(Index i=0;i<dims.size();++i)if(a[i]!=b[i])changed.push_back(i);supports.push_back(std::move(changed));}}
    auto components=support_components(supports);if(components.size()<2)return {};std::vector<Index> owner(leaves.size()),sizes, strides(leaves.size());Index stride=1;for(Index i=leaves.size();i;--i){strides[i-1]=stride;stride*=dims[i-1];}
    std::vector<FactorModes> result;for(Index k=0;k<components.size();++k){auto local=factor_space(leaves,components[k]);sizes.push_back(local.numeric_dim());for(auto axis:components[k])owner[axis]=k;result.push_back({components[k],local,{}});}
    for(const auto&[frequency,entries]:values){
        std::vector<ExactEntries> local(components.size());std::vector<std::map<Coordinate,Index>> counts(components.size());
        for(const auto&[ij,z]:entries)if(ij.first!=ij.second){budget.spend(1+dims.size());budget.coefficient(z.bit_size());const auto&a=coordinates(ij.first),&b=coordinates(ij.second);Index group=components.size();for(Index i=0;i<dims.size();++i)if(a[i]!=b[i]){if(group==components.size())group=owner[i];else if(owner[i]!=group)return {};}
            Coordinate key{local_index(a,components[group],dims),local_index(b,components[group],dims)};auto known=local[group].find(key);if(known!=local[group].end()&&known->second!=z)return {};local[group][key]=z;++counts[group][key];}
        for(Index k=0;k<components.size();++k)for(const auto&[ij,count]:counts[k])if(count!=dimension/sizes[k])return {};
        auto base=at(entries,0,0);std::vector<std::vector<ExactComplex>> diagonals(components.size());
        for(Index k=0;k<components.size();++k){std::vector<Index> shape;for(auto axis:components[k])shape.push_back(dims[axis]);for(Index i=0;i<sizes[k];++i){budget.spend(1+shape.size());auto row=digits(i,shape);Index position=0;for(Index axis=0;axis<row.size();++axis)position+=row[axis]*strides[components[k][axis]];ExactComplex z=at(entries,position,position)-base;if(k==0)z+=base;budget.coefficient(z.bit_size());diagonals[k].push_back(z);if(z)local[k][{i,i}]=z;}}
        for(Index i=0;i<dimension;++i){const auto&row=coordinates(i);ExactComplex total;for(Index k=0;k<components.size();++k){budget.spend(1+total.bit_size()/64);total+=diagonals[k][local_index(row,components[k],dims)];budget.coefficient(total.bit_size());}if(total!=at(entries,i,i))return {};}
        for(Index k=0;k<components.size();++k)if(!local[k].empty())for(const auto&[ij,z]:local[k])result[k].modes[frequency][ij]=z.numeric();
    }
    result.erase(std::remove_if(result.begin(),result.end(),[](const FactorModes&f){return f.modes.empty();}),result.end());return result;
    }catch(const Unproved&){return {};}
}

std::optional<SparseModes> density_generator_modes(const std::vector<SparseModes>&groups,Index dimension,
                                                  const std::optional<std::vector<Index>>&positions,
                                                  const std::vector<Index>&silent){
    try{
    ProofBudget budget;
    if(groups.size()<2)return {};
    Index size;
    if(positions)size=positions->size();else{if(dimension&&dimension>std::numeric_limits<Index>::max()/dimension)return {};size=dimension*dimension;}
    if(size>coordinate_capacity*4)return {};
    auto active=[&](Index channel){return std::find(silent.begin(),silent.end(),channel)==silent.end();};
    const auto&drift=groups[0];Index factored=0;
    for(const auto&[w,e]:drift)factored+=e.size();
    for(Index i=2;i<groups.size();++i)if(active(i-2))for(const auto&[w,e]:groups[i])factored+=e.size();
    if(!positions){long double work=2.0L*dimension*factored;for(Index i=2;i<groups.size();++i)if(active(i-2))for(const auto&[w,e]:groups[i])if(static_cast<long double>(e.size())*e.size()>work)return {};}
    using Columns=std::map<Index,std::vector<std::pair<Index,std::complex<double>>>>;
    using ColumnPtr=std::shared_ptr<const Columns>;
    auto columns=[&](const SparseEntries&e,bool conjugate)->ColumnPtr{budget.spend(e.size());auto out=std::make_shared<Columns>();for(const auto&[ij,z]:e)(*out)[ij.second].push_back({ij.first,conjugate?std::conj(z):z});return out;};
    struct Terms{std::vector<ColumnPtr> left,right;std::vector<std::pair<ColumnPtr,ColumnPtr>> recycling;};
    std::map<Rational,Terms> terms;
    for(const auto&[w,e]:drift){terms[w].left.push_back(columns(e,false));terms[-w].right.push_back(columns(e,true));}
    Index pairs=0;
    for(Index i=2;i<groups.size();++i)if(active(i-2)){
        const auto&channel=groups[i];if(channel.size()&&channel.size()>(8192-pairs)/channel.size())return {};pairs+=channel.size()*channel.size();
        std::map<Rational,ColumnPtr>forward,backward;
        // Every original mode's adjacency is shared by all difference pairs.
        // Pair formation retains references instead of copying its full graph.
        for(const auto&[w,e]:channel){forward.emplace(w,columns(e,false));backward.emplace(w,columns(e,true));}
        for(const auto&[w,a]:forward)for(const auto&[v,b]:backward)terms[w-v].recycling.emplace_back(a,b);
    }
    if(terms.size()&&(size+1)>((128u<<20)/8)/terms.size())return {};
    std::map<Index,Index> compressed;if(positions)for(Index i=0;i<positions->size();++i)compressed.emplace((*positions)[i],i);
    SparseModes result;Index stored=0;
    for(const auto&[w,group]:terms){SparseEntries entries;
        for(Index col=0;col<size;++col){budget.spend(1+group.left.size()+group.right.size()+group.recycling.size());Index position=positions?(*positions)[col]:col;Index i=position%dimension,j=position/dimension;std::map<Index,std::complex<double>> column;
            for(const auto&a:group.left){auto it=a->find(i);if(it!=a->end()){budget.spend(it->second.size());for(const auto&[row,z]:it->second)column[row+j*dimension]+=z;}}
            for(const auto&b:group.right){auto it=b->find(j);if(it!=b->end()){budget.spend(it->second.size());for(const auto&[row,z]:it->second)column[i+row*dimension]+=z;}}
            for(const auto&[a,b]:group.recycling){auto left=a->find(i),right=b->find(j);if(left==a->end()||right==b->end())continue;budget.spend(left->second.size()*right->second.size());for(const auto&[row,c]:left->second)for(const auto&[other,d]:right->second){column[row+other*dimension]+=c*d;if(stored+entries.size()+column.size()>coordinate_capacity)return {};}}
            for(const auto&[row,z]:column)if(z!=std::complex<double>{}){Index selected=row;if(positions){auto it=compressed.find(row);if(it==compressed.end())throw std::invalid_argument("density coordinate selection is not invariant: generator leakage");selected=it->second;}entries.emplace(Coordinate{selected,col},z);}
            if(stored+entries.size()>coordinate_capacity)return {};
        }
        if(!entries.empty()){stored+=entries.size();result.emplace(w,std::move(entries));}
    }
    return result;
    }catch(const Unproved&){return {};}
}
bool triangular_jordan_edge(const SparseEntries&entries){
    std::optional<bool> upper;std::map<Index,Index> closest;
    for(const auto&[ij,z]:entries){auto[i,j]=ij;if(i==j)continue;if(!upper)upper=i<j;else if(*upper!=(i<j))return false;auto old=closest.find(i);Index distance=i>j?i-j:j-i;if(old==closest.end()||distance<(i>old->second?i-old->second:old->second-i))closest[i]=j;}
    auto diagonal=[&](Index i){auto it=entries.find({i,i});return it==entries.end()?std::complex<double>{}:it->second;};
    for(const auto&[i,j]:closest)if(diagonal(i)==diagonal(j))return true;return false;
}
std::optional<std::pair<std::vector<Index>,std::vector<Index>>> feed_forward_support(const SparseEntries&base,const std::vector<SparseEntries>&harmonics){
    std::map<Index,std::set<Index>>forward,reverse;for(const auto&[ij,z]:base){forward[ij.second].insert(ij.first);reverse[ij.first].insert(ij.second);}std::set<Index>outputs,inputs;for(const auto&e:harmonics)for(const auto&[ij,z]:e){outputs.insert(ij.first);inputs.insert(ij.second);}
    auto closure=[](const std::map<Index,std::set<Index>>&edges,std::set<Index>seed){std::vector<Index>pending(seed.begin(),seed.end());while(!pending.empty()){Index i=pending.back();pending.pop_back();auto next=edges.find(i);if(next!=edges.end())for(auto j:next->second)if(seed.insert(j).second)pending.push_back(j);}return seed;};
    outputs=closure(forward,std::move(outputs));inputs=closure(reverse,std::move(inputs));if(outputs.empty()||inputs.empty())return {};std::vector<Index>intersection;std::set_intersection(outputs.begin(),outputs.end(),inputs.begin(),inputs.end(),std::back_inserter(intersection));if(!intersection.empty())return {};return std::make_pair(std::vector<Index>(inputs.begin(),inputs.end()),std::vector<Index>(outputs.begin(),outputs.end()));
}
} // namespace hb::structure
