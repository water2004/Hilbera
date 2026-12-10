#pragma once

// Exact arithmetic belongs to the host mathematical core. It is deliberately
// independent of Python, Runtime precision and device storage.
#include <boost/multiprecision/cpp_int.hpp>
#include <boost/multiprecision/integer.hpp>
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace hb::algebra {

using ExactInteger = boost::multiprecision::cpp_int;

struct Unproved : std::runtime_error {
    explicit Unproved(const char *message) : std::runtime_error(message) {}
};

inline std::size_t integer_bits(const ExactInteger &x) {
    return x == 0 ? 0 : boost::multiprecision::msb(x < 0 ? -x : x) + 1;
}

inline ExactInteger integer_gcd(ExactInteger a, ExactInteger b) {
    if (a < 0) a = -a;
    if (b < 0) b = -b;
    while (b != 0) { ExactInteger r = a % b; a = std::move(b); b = std::move(r); }
    return a;
}

// Individual exact constants have a hard bit bound. The enclosing proof also
// accounts for total bit work, entries and live data, rather than just matrix
// coordinates. An exhausted budget means unknown, never a proof of zero.
struct ProofBudget {
    std::size_t entries = 524288;
    std::size_t work = 1u << 24;
    std::size_t bits = 16384;
    std::size_t byte_work = 64u << 20;
    std::size_t depth = 0;
    void coefficient(std::size_t width) {
        if (width > 4*bits) throw Unproved("exact coefficient exceeds bit budget");
        // Count all created coefficient storage conservatively, including
        // short lived intermediate values. This bounds both memory and
        // allocation work without a global arithmetic allocator.
        const auto bytes = 64 + (width+7)/8;
        if (bytes > byte_work) throw Unproved("exact coefficient memory budget exceeded");
        byte_work -= bytes;
    }
    void spend(std::size_t amount = 1) {
        if (amount > work) throw Unproved("structural proof work budget exceeded");
        work -= amount;
    }
    void storage(std::size_t amount) const {
        if (amount > entries) throw Unproved("structural proof storage budget exceeded");
    }
};

// Recursive readers may stop a proof before exhausting the native call stack.
// This does not limit the mathematical DAG or its numerical evaluation.
struct ProofFrame {
    ProofBudget& budget;
    explicit ProofFrame(ProofBudget& value):budget(value){
        if(budget.depth>=512)throw Unproved("structural proof nesting budget exceeded");
        ++budget.depth;
    }
    ~ProofFrame(){--budget.depth;}
    ProofFrame(const ProofFrame&)=delete;
    ProofFrame& operator=(const ProofFrame&)=delete;
};

class Rational {
    ExactInteger n_ = 0, d_ = 1;
    static void bounded(const ExactInteger &x) {
        if (integer_bits(x) > 16384) throw Unproved("exact coefficient exceeds bit budget");
    }
    void normalize() {
        if (d_ == 0) throw std::domain_error("division by zero");
        if (d_ < 0) { n_ = -n_; d_ = -d_; }
        if (n_ == 0) { d_ = 1; return; }
        bounded(n_); bounded(d_);
        ExactInteger divisor = integer_gcd(n_, d_);
        n_ /= divisor; d_ /= divisor;
    }
public:
    Rational() = default;
    Rational(std::int64_t value) : n_(value) {}
    explicit Rational(ExactInteger value) : n_(std::move(value)) { bounded(n_); }
    Rational(ExactInteger numerator, ExactInteger denominator)
        : n_(std::move(numerator)), d_(std::move(denominator)) { normalize(); }
    static Rational binary(double value) {
        if (!std::isfinite(value)) throw Unproved("nonfinite exact coefficient");
        if (value == 0) return {};
        std::uint64_t raw;
        std::memcpy(&raw, &value, sizeof(raw));
        const bool negative = (raw >> 63) != 0;
        const unsigned exponent = static_cast<unsigned>((raw >> 52) & 2047);
        std::uint64_t mantissa = raw & ((std::uint64_t(1) << 52) - 1);
        int shift;
        if (exponent) { mantissa |= std::uint64_t(1) << 52; shift = int(exponent) - 1075; }
        else shift = -1074;
        ExactInteger numerator = mantissa, denominator = 1;
        if (shift >= 0) numerator <<= shift; else denominator <<= -shift;
        if (negative) numerator = -numerator;
        return {std::move(numerator), std::move(denominator)};
    }
    const ExactInteger &numerator() const { return n_; }
    const ExactInteger &denominator() const { return d_; }
    std::size_t bit_size() const { return integer_bits(n_) + integer_bits(d_); }
    explicit operator bool() const { return n_ != 0; }
    bool integer() const { return d_ == 1; }
    double real64() const {
        if (n_ == 0) return 0;
        const auto a = integer_bits(n_), b = integer_bits(d_);
        // These integer inputs are exactly representable, so ordinary IEEE
        // division already performs the one required rounding.
        if (a <= 53 && b <= 53) return n_.convert_to<double>() / d_.convert_to<double>();

        const bool negative = n_ < 0;
        const double sign = negative ? -1.0 : 1.0;
        int exponent = static_cast<int>(a) - static_cast<int>(b);
        if (exponent > 1024) return std::copysign(std::numeric_limits<double>::infinity(), sign);
        if (exponent < -1075) return std::copysign(0.0, sign);
        ExactInteger numerator = negative ? -n_ : n_;
        if (exponent >= 0 ? numerator < (d_ << exponent) : (numerator << -exponent) < d_)
            --exponent;
        if (exponent > 1023) return std::copysign(std::numeric_limits<double>::infinity(), sign);
        if (exponent < -1075) return std::copysign(0.0, sign);

        // Round the exact ratio once, to a 53-bit significand for normals or
        // the fixed 2^-1074 grid for subnormals. Separately rounding/truncating
        // numerator and denominator before division can lose one ULP, which
        // also changes waiting-probability root-search work.
        const int shift = std::max(exponent - 52, -1074);
        ExactInteger denominator = d_;
        if (shift < 0) numerator <<= -shift;
        else denominator <<= shift;
        ExactInteger mantissa, remainder;
        boost::multiprecision::divide_qr(numerator, denominator, mantissa, remainder);
        remainder <<= 1;
        if (remainder > denominator || (remainder == denominator && (mantissa & 1) != 0))
            ++mantissa;
        const double result = std::ldexp(mantissa.convert_to<double>(), shift);
        return std::copysign(result, sign);
    }
    std::string str() const { return n_.convert_to<std::string>() + "/" + d_.convert_to<std::string>(); }
    friend bool operator==(const Rational &a, const Rational &b) { return a.n_ == b.n_ && a.d_ == b.d_; }
    friend bool operator!=(const Rational &a, const Rational &b) { return !(a == b); }
    friend bool operator<(const Rational &a, const Rational &b) { return a.n_ * b.d_ < b.n_ * a.d_; }
    friend bool operator>(const Rational &a, const Rational &b) { return b < a; }
    friend bool operator<=(const Rational &a, const Rational &b) { return !(b < a); }
    friend bool operator>=(const Rational &a, const Rational &b) { return !(a < b); }
    Rational operator-() const { Rational result=*this;result.n_=-result.n_;return result; }
    friend Rational operator+(const Rational &a, const Rational &b) {
        if(!a)return b;if(!b)return a;
        ExactInteger common = integer_gcd(a.d_, b.d_);
        ExactInteger ad = a.d_ / common, bd = b.d_ / common;
        return {a.n_ * bd + b.n_ * ad, ad * b.d_};
    }
    friend Rational operator-(const Rational &a, const Rational &b) { return a + -b; }
    friend Rational operator*(const Rational &a, const Rational &b) {
        if(!a||!b)return {};
        if(a.d_==1&&a.n_==1)return b;if(b.d_==1&&b.n_==1)return a;
        if(a.d_==1&&a.n_==-1)return -b;if(b.d_==1&&b.n_==-1)return -a;
        ExactInteger ac = integer_gcd(a.n_, b.d_), bc = integer_gcd(b.n_, a.d_);
        return {(a.n_ / ac) * (b.n_ / bc), (a.d_ / bc) * (b.d_ / ac)};
    }
    friend Rational operator/(const Rational &a, const Rational &b) {
        if (!b) throw std::domain_error("division by zero");
        return a * Rational(b.d_, b.n_);
    }
    Rational &operator+=(const Rational &b) { return *this = *this + b; }
    Rational &operator-=(const Rational &b) { return *this = *this - b; }
    Rational &operator*=(const Rational &b) { return *this = *this * b; }
    Rational &operator/=(const Rational &b) { return *this = *this / b; }
};

inline Rational exact_sqrt(const Rational &r) {
    if (r < Rational(0)) throw Unproved("irrational exact square root");
    ExactInteger n = boost::multiprecision::sqrt(r.numerator());
    ExactInteger d = boost::multiprecision::sqrt(r.denominator());
    if (n*n != r.numerator() || d*d != r.denominator()) throw Unproved("irrational exact square root");
    return {std::move(n), std::move(d)};
}

struct ExactComplex {
    Rational real, imag;
    ExactComplex() = default;
    ExactComplex(std::int64_t value) : real(value) {}
    ExactComplex(Rational re, Rational im = {}) : real(std::move(re)), imag(std::move(im)) {}
    explicit ExactComplex(std::complex<double> z) : real(Rational::binary(z.real())), imag(Rational::binary(z.imag())) {}
    explicit operator bool() const { return bool(real) || bool(imag); }
    std::complex<double> numeric() const { return {real.real64(), imag.real64()}; }
    ExactComplex conjugate() const { return {real, -imag}; }
    std::size_t bit_size() const { return real.bit_size() + imag.bit_size(); }
    friend bool operator==(const ExactComplex &a, const ExactComplex &b) { return a.real == b.real && a.imag == b.imag; }
    friend bool operator!=(const ExactComplex &a, const ExactComplex &b) { return !(a == b); }
    ExactComplex operator-() const { return {-real, -imag}; }
    friend ExactComplex operator+(const ExactComplex &a, const ExactComplex &b) { return {a.real+b.real, a.imag+b.imag}; }
    friend ExactComplex operator-(const ExactComplex &a, const ExactComplex &b) { return a + -b; }
    friend ExactComplex operator*(const ExactComplex &a, const ExactComplex &b) {
        if(!a.imag)return {a.real*b.real,a.real*b.imag};
        if(!b.imag)return {a.real*b.real,a.imag*b.real};
        if(!a.real)return {-a.imag*b.imag,a.imag*b.real};
        if(!b.real)return {-a.imag*b.imag,a.real*b.imag};
        return {a.real*b.real-a.imag*b.imag, a.real*b.imag+a.imag*b.real};
    }
    friend ExactComplex operator/(const ExactComplex &a, const ExactComplex &b) {
        if(!b.imag)return {a.real/b.real,a.imag/b.real};
        Rational denominator = b.real*b.real + b.imag*b.imag;
        ExactComplex product = a * b.conjugate();
        return {product.real/denominator, product.imag/denominator};
    }
    ExactComplex &operator+=(const ExactComplex &b) { return *this = *this+b; }
    ExactComplex &operator-=(const ExactComplex &b) { return *this = *this-b; }
    ExactComplex &operator*=(const ExactComplex &b) { return *this = *this*b; }
    ExactComplex &operator/=(const ExactComplex &b) { return *this = *this/b; }
    ExactComplex power(long exponent, ProofBudget &budget) const {
        if (exponent < -4096 || exponent > 4096) throw Unproved("excessive exact exponent");
        ExactComplex base = exponent < 0 ? ExactComplex(1) / *this : *this, result(1);
        if (exponent < 0) exponent = -exponent;
        while (exponent) {
            budget.spend(std::max<std::size_t>(1, base.bit_size()/64));
            if (exponent & 1) { result *= base; budget.coefficient(result.bit_size()); }
            exponent >>= 1;
            if (exponent) { base *= base; budget.coefficient(base.bit_size()); }
        }
        return result;
    }
};

} // namespace hb::algebra
