#pragma once
#include "execution/context.hpp"
#include "structure/lindblad.hpp"
#include "dynamics/generator.hpp"
#include <functional>
#include <mutex>
#include <variant>

namespace hb::execution {
struct ProductTerm { algebra::Expr coefficient; std::vector<algebra::Expr> parts; };
using ProductPartition = std::vector<std::pair<algebra::Space,algebra::Space>>;
struct ProductView : std::enable_shared_from_this<ProductView> {
    algebra::Space source,target;
    ProductPartition groups;
    std::vector<ProductTerm> terms;
    ProductView(algebra::Space source,algebra::Space target,ProductPartition groups,std::vector<ProductTerm> terms)
        :source(std::move(source)),target(std::move(target)),groups(std::move(groups)),terms(std::move(terms)){}
    ProductView(const ProductView& other)
        :source(other.source),target(other.target),groups(other.groups),terms(other.terms){}
    algebra::BigInt elements() const;
    algebra::BigInt full_elements() const;
    algebra::BigInt gram_work() const;
    bool profitable(bool gram = true,bool dispatch = false) const;
    // Retaining an already proved decomposition is independent of the cost
    // of using it for one reduction or solver dispatch. A local linear map
    // can coarsen factors, but does not need to discard an unchanged sum.
    bool preserves(const ProductView& input) const;
private:
    mutable std::mutex costs_mutex_;
    mutable std::optional<algebra::BigInt> elements_,gram_work_;
};
using ProductPtr = std::shared_ptr<const ProductView>;
ProductPtr product_terms(const algebra::Expr&,const ProductPartition& partition = {});
ProductPtr align_products(const ProductView&,const ProductPartition&);
algebra::Expr product_expression(const ProductView&, algebra::MathematicalProperties properties = {});
algebra::Expr product_coefficient(const algebra::Expr&,const algebra::Expr&);
algebra::Expr resident_products(Context&,const ProductView&);
struct ProductInnerResult { Complex value; bool reliable; double error=0; };
// The caller can recover an ill-conditioned Gram contraction from exact
// coordinates or a scaled residual without first squaring an underflowed norm.
ProductInnerResult checked_inner_products(Context&,const ProductView&,const ProductView&,bool same = false);
Complex inner_products(Context&,const ProductView&,const ProductView&,bool same = false);
Complex trace_products(Context&,const ProductView&);
ProductInnerResult checked_trace_products(Context&,const ProductView&);
std::optional<Complex> factor_inner(Context&,const algebra::Expr&,const algebra::Expr&);
std::optional<Complex> factor_trace(Context&,const algebra::Expr&);
std::optional<Complex> factor_scalar(Context&,const algebra::Expr&);
algebra::Expr factor_action(Context&,const algebra::Expr& operation,const algebra::Expr& state);
algebra::Expr factor_kraus(Context&,const algebra::Expr& state,const std::vector<algebra::Expr>& amplitudes,bool keep_pure = false);
algebra::Expr factor_normalized(Context&,const algebra::Expr& state,double weight,bool pure);
std::vector<algebra::Expr> factor_normalized_branches(Context&,
    const std::vector<algebra::Expr>& states,double weight,bool pure);
algebra::Expr factor_partial_trace(Context&,const algebra::Expr& state,const algebra::Space& over,bool pure);
ProductPtr imported_products(Context&,const ProductView&);
ProductPtr scaled_products(const ProductView&,Complex coefficient);
ProductPtr linear_products(const std::vector<ProductPtr>&,const std::vector<Complex>& coefficients);
using ProductValue = std::variant<ProductPtr,Resident>;
ProductValue combine_products(Context&,const std::vector<ProductValue>&,const std::vector<Complex>& coefficients);
bool validate_products(Context&,const ProductView&,const algebra::Expr& original,bool pure,bool positive = false);

struct EvolutionOptions;
class Kernel;
class PreparedModel;
class ProductTrajectory : public std::enable_shared_from_this<ProductTrajectory> {
public:
    explicit ProductTrajectory(const std::shared_ptr<Kernel>&,const ProductPartition& partition = {});
    ~ProductTrajectory();
    algebra::Expr apply(const algebra::Expr& state, const EvolutionOptions&,
                        UniformCallback uniform = {}, JumpObserver observe = {});
    // A compact continuation can use a selected waiting flow without taking
    // the product-state entry. Refresh only that selection after its work.
    void account_kernel(const Kernel* kernel) noexcept;
    // Retained preparation only: never follow the weak original model back
    // into its trajectory. Budget callbacks hold their owner weakly.
    std::size_t storage_bytes() const noexcept;
    void observe_storage(std::function<void(std::size_t)> observer);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
algebra::Expr try_product_evolution(std::shared_ptr<Context> context,
    const algebra::Expr& state, bool pure, bool positive,
    const algebra::Space& space, const std::vector<algebra::Expr>& coherent,
    const std::vector<algebra::Expr>& channels, const EvolutionOptions& options,
    bool sampled = false, const std::vector<Index>& silent = {},
    UniformCallback uniform = {},
    JumpObserver observe = {}, bool normalize = true,
    std::shared_ptr<PreparedModel> prepared = {});
}
