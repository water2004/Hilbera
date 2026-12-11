#include "implicit.hpp"
#include "linear_solve.hpp"
#include "runtime/orthogonalization.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

namespace hb {
namespace {

constexpr double gamma=0.585786437626904951198311275790301921;
constexpr double beta=gamma/2;
constexpr double bdf=1/(gamma*(2-gamma));
constexpr double previous=-(1-gamma)*(1-gamma)/(gamma*(2-gamma));

struct StageFactor {
    Factorization factor;
};

class Stages {
    Runtime& rt;
    const Clock& clock;
    const MatrixAt& matrix;
    ImplicitStatistics& stats;
    Array identity, coefficient, rhs, action, residual, norm_scratch;
    const double budget;
    bool reuse;

    Array backsolve(const Factorization& factor,const Array& input) {
        ++stats.solves;
        try{return rt.solve(factor,input);}
        catch(const std::runtime_error& error){
            if(std::string(error.what())=="dense LU solution underflows selected precision")
                throw ImplicitPrecisionFailure(error.what());
            throw;
        }
    }

    Array solve(double time,double h,const Array& input,StageFactor& cached) {
        const auto& a=matrix(time);++stats.matrices;
        rt.linear(coefficient,{identity,a},{1,-beta*h});
        if(!cached.factor.storage || !reuse){
            cached.factor=rt.factor(coefficient);++stats.factorizations;
        }
        auto answer=backsolve(cached.factor,input);
        const auto actual_residual=[&](const Array& x){
            rt.gemm(action,coefficient,x,false,false,1,0);++stats.actions;
            rt.linear(residual,{input,action},{1,-1});
            return runtime_ops::balanced_norm(rt,residual,norm_scratch);
        };
        double error=actual_residual(answer);
        if(error>budget && reuse){
            // An old LU is only an inverse action. FGMRES always applies the
            // actual stage matrix and checks its ORIGINAL residual. The
            // dissipative contract bounds forward stage error by that norm.
            IterativeSolveStats work;
            const LinearSolveAction apply=[&](const Array& x){
                auto result=rt.empty(x.rows,x.cols);
                rt.gemm(result,coefficient,x,false,false,1,0);++stats.actions;return result;
            };
            const LinearSolveAction precondition=[&](const Array& x){
                return backsolve(cached.factor,x);
            };
            try{
                answer=flexible_linear_solve(rt,apply,precondition,input,1.,0.,budget/std::sqrt(double(input.cols)),&work,&answer);
                error=actual_residual(answer);
            }catch(const std::runtime_error&){
                // A coefficient or step change can spoil the frozen inverse.
                // Refactor this new matrix; never solve the previous model.
                cached.factor=rt.factor(coefficient);++stats.factorizations;++stats.refactorizations;
                answer=backsolve(cached.factor,input);
                error=actual_residual(answer);
            }
            // Failed frozen-inverse attempts still consumed Krylov work.
            stats.corrections+=work.iterations;
            stats.workspace_bytes=std::max(stats.workspace_bytes,work.workspace_bytes);
        }
        // Direct factors also receive explicit residual correction. This is
        // needed when LU's default RHS-relative acceptance would consume a
        // much tighter integration absolute budget.
        for(int iteration=0;error>budget&&iteration<3;++iteration){
            auto correction=backsolve(cached.factor,residual);++stats.corrections;
            rt.linear(answer,{answer,correction},{1,1});
            error=actual_residual(answer);
        }
        stats.largest_stage_residual=std::max(stats.largest_stage_residual,error);
        stats.largest_stage_budget_ratio=std::max(stats.largest_stage_budget_ratio,error/budget);
        if(!std::isfinite(error)||error>budget)
            throw ImplicitPrecisionFailure("implicit stage cannot meet the integration error budget in this precision");
        return answer;
    }

public:
    Stages(Runtime& runtime,const Array& state,const Clock& time,const MatrixAt& at,
           ImplicitStatistics& diagnostics,bool reuse_factors)
        :rt(runtime),clock(time),matrix(at),stats(diagnostics),
         identity(runtime_ops::identity(rt,state.rows)),coefficient(rt.empty(state.rows,state.rows)),
         rhs(rt.empty(state.rows,state.cols)),action(rt.empty(state.rows,state.cols)),
         residual(rt.empty(state.rows,state.cols)),
         // Each of the six solves consumes at most one percent of the
         // absolute local budget, including the modest TR/BDF combination.
         // There is deliberately no unit-scale or independent RHS tolerance.
         budget(clock.atol*.01),reuse(reuse_factors){
        if(!(budget>0)||!std::isfinite(budget))
            throw ImplicitPrecisionFailure("implicit stage budget is unrepresentable");
    }

    Array step(const Array& state,double elapsed,double h,StageFactor& cached) {
        const auto& start=matrix(clock.at(elapsed));++stats.matrices;
        rt.gemm(action,start,state,false,false,1,0);++stats.actions;
        rt.linear(rhs,{state,action},{1,beta*h});
        auto middle=solve(clock.at(elapsed+gamma*h),h,rhs,cached);
        rt.linear(rhs,{middle,state},{bdf,previous});
        return solve(clock.at(elapsed+h),h,rhs,cached);
    }
};

} // namespace

Array implicit_endpoint(Runtime& rt,const Array& state,const Clock& clock,const MatrixAt& matrix,
                        ImplicitStatistics& stats,bool reuse) {
    stats={};stats.used=true;
    if(clock.event_search)
        throw std::invalid_argument("implicit endpoint integration does not provide event interpolation");
    if(!state.rows||!state.cols||clock.duration==0)return rt.copy(state);
    Stages stages(rt,state,clock,matrix,stats,reuse);
    auto current=rt.copy(state),delta=rt.empty(state.rows,state.cols);
    const auto& initial=matrix(clock.left);++stats.matrices;
    auto slope=rt.empty(state.rows,state.cols);rt.gemm(slope,initial,state,false,false,1,0);++stats.actions;
    const double magnitude=rt.max_abs(state),speed=rt.max_abs(slope);
    double step=std::min(clock.duration,clock.max_step);
    if(speed>0)step=std::min(step,.1*std::max(magnitude,clock.atol)/speed);
    double elapsed=0;bool rejected=false;
    const std::size_t item=rt.fp32?8:16;
    const std::size_t fixed=(4*state.rows*state.rows+11*state.size())*item
                           +2*rt.factor_storage_bytes(state.rows);
    for(std::size_t attempt=0;attempt<max_integration_steps;++attempt){
        const double end=step>=clock.duration-elapsed?clock.duration:elapsed+step;
        const double h=end-elapsed;
        if(!(h>0)||elapsed+h/2==elapsed)
            throw std::runtime_error("implicit propagation step cannot be resolved at this precision");
        StageFactor full,half;
        auto coarse=stages.step(current,elapsed,h,full);
        auto middle=stages.step(current,elapsed,h/2,half);
        auto fine=stages.step(middle,elapsed+h/2,h/2,half);
        // Step doubling estimates the local error of the TWO half steps.
        // Keep that solution, without Richardson extrapolation or projection.
        rt.linear(delta,{fine,coarse},{1./3,-1./3});
        const double error=rt.error(current,fine,delta,clock.rtol,clock.atol);
        const bool accepted=std::isfinite(error)&&error<=1;
        double growth=std::isfinite(error)?std::clamp(.9*std::pow(error,-1./3),.2,5.):.2;
        if(accepted){
            ++stats.accepted;current=std::move(fine);elapsed=end;
            if(end==clock.duration){stats.workspace_bytes+=fixed;return current;}
        }else ++stats.rejected;
        step=std::min({clock.max_step,clock.duration-elapsed,h*(rejected?std::min(growth,1.):growth)});
        rejected=!accepted;
    }
    throw std::runtime_error("implicit propagation exceeded the adaptive step limit");
}

} // namespace hb
