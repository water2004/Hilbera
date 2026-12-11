#include "algebra/time.hpp"

#include <algorithm>
#include <cmath>
#include <deque>
#include <mutex>
#include <numeric>
#include <unordered_map>
#include <unordered_set>

namespace hb::algebra {

Expr piecewise_expression(std::vector<std::pair<double,double>> intervals,
                         std::vector<Expr> values, Expr otherwise) {
    if(intervals.size()!=values.size())throw std::invalid_argument("piecewise intervals and values disagree");
    if(!otherwise||!otherwise->scalar())throw AlgebraError("piecewise values must be scalar expressions");
    std::vector<std::size_t> order(intervals.size());std::iota(order.begin(),order.end(),0);
    for(std::size_t i=0;i<intervals.size();++i){
        const auto [start,end]=intervals[i];
        if(!std::isfinite(start)||!std::isfinite(end)||!(start<end))
            throw std::invalid_argument("piecewise requires finite intervals with start < end");
        if(!values[i]||!values[i]->scalar())throw AlgebraError("piecewise values must be scalar expressions");
    }
    std::sort(order.begin(),order.end(),[&](auto a,auto b){return intervals[a].first<intervals[b].first;});
    std::vector<std::pair<double,double>> sorted;std::vector<Expr> children{std::move(otherwise)};
    for(auto i:order){
        if(!sorted.empty()&&intervals[i].first<sorted.back().second)
            throw std::invalid_argument("piecewise intervals must not overlap");
        sorted.push_back(intervals[i]);children.push_back(std::move(values[i]));
    }
    if(sorted.empty())return children.front();
    return make_expression("piecewise",std::move(children),Space::unit(),Space::unit(),false,{},0,{},
                           std::make_shared<PiecewiseIntervals>(std::move(sorted)));
}

std::size_t piecewise_child(const Expr& expression,double time) {
    const auto leaf=std::dynamic_pointer_cast<const PiecewiseIntervals>(expression->leaf);
    if(!leaf)throw std::invalid_argument("piecewise expression has no interval data");
    const auto& intervals=leaf->intervals;
    const auto found=std::upper_bound(intervals.begin(),intervals.end(),time,
        [](double point,const auto& interval){return point<interval.first;});
    if(found==intervals.begin())return 0;
    const auto previous=std::prev(found);
    return time<previous->second?std::size_t(previous-intervals.begin())+1:0;
}

std::vector<double> time_breakpoints(const std::vector<Expr>& expressions,double start,double duration) {
    if(!std::isfinite(start)||!std::isfinite(duration)||duration<0||!std::isfinite(start+duration))
        throw std::invalid_argument("time structure requires a finite forward interval");
    std::vector<double> result;std::vector<Expr> pending=expressions;
    std::unordered_set<std::uint64_t> seen;
    while(!pending.empty()){
        auto node=pending.back();pending.pop_back();
        if(!node->has_piecewise||!seen.insert(node->id).second)continue;
        if(node->operation=="piecewise"){
            const auto leaf=std::dynamic_pointer_cast<const PiecewiseIntervals>(node->leaf);
            if(!leaf)throw std::invalid_argument("piecewise expression has no interval data");
            for(const auto& interval:leaf->intervals)for(double point:{interval.first,interval.second})
                if(point>start&&point-start<duration)result.push_back(point);
        }
        pending.insert(pending.end(),node->children.begin(),node->children.end());
    }
    std::sort(result.begin(),result.end());result.erase(std::unique(result.begin(),result.end()),result.end());
    return result;
}

Expr time_branch(const Expr& expression,double time) {
    if(!std::isfinite(time))throw std::invalid_argument("time must be finite");
    if(!expression->has_piecewise)return expression;
    // Bounded structural memoization keeps unchanged interval models reusable.
    // Weak entries do not prolong callbacks, resident resources or models.
    // Prepared plans own live results under their usual independent budgets.
    // Branch identity includes exact selected child ids.
    struct Entry {std::weak_ptr<const Expression> original,result;std::vector<std::uint64_t> children;};
    static std::mutex mutex;
    static std::deque<Entry> cache;
    std::unordered_map<std::uint64_t,Expr> memo;
    std::function<Expr(const Expr&)> visit=[&](const Expr& node)->Expr{
        if(!node->has_piecewise)return node;
        if(auto found=memo.find(node->id);found!=memo.end())return found->second;
        if(node->operation=="piecewise"){
            auto result=visit(node->children.at(piecewise_child(node,time)));
            memo.emplace(node->id,result);return result;
        }
        std::vector<Expr> children;children.reserve(node->children.size());
        for(const auto& child:node->children)children.push_back(visit(child));
        std::vector<std::uint64_t> identities;for(const auto& child:children)identities.push_back(child->id);
        Expr result;
        {
            std::lock_guard lock(mutex);
            for(const auto& entry:cache)if(entry.original.lock()==node&&entry.children==identities){result=entry.result.lock();if(result)break;}
        }
        if(!result){
            result=with_operand(make_expression(node->operation,children,node->source,node->target,node->scoped,
                node->value,node->integer,node->indices,node->leaf,node->frequency),node->operand);
            std::lock_guard lock(mutex);
            // Bound both node count and fan-out; a large one-off expression
            // should not evict useful small scalar branches by retaining itself.
            if(children.size()<=64){if(cache.size()==256)cache.pop_front();cache.push_back({node,result,std::move(identities)});}
        }
        memo.emplace(node->id,result);return result;
    };
    return visit(expression);
}

} // namespace hb::algebra
