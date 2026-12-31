// Double-precision minimum-phase FIR parametric EQ with Uniformly Partitioned
// FFT Overlap-Add (UPOLS / Frequency-Domain Delay Line).
//
// Namespace : fb2k_peq64
// Domain    : 64-bit float audio EQ (8 kHz .. 768 kHz, e.g. 44.1k .. 384k)
// Filter set: PEQ (2nd), Low Shelf (1st/2nd), High Shelf (1st/2nd), LPF (1st), HPF (1st)
// Model     :
//  * All enabled bands are designed as exact bilinear prototypes in double-double
//    (~106-bit) arithmetic and evaluated into ONE causal minimum-phase FIR h[0..L-1]
//    partition-by-partition until the actual measured block peak decays below
//    `tail_db` (up to 2,097,152 samples = 5.46 s @ 384 kHz, 47.6 s @ 44.1 kHz).
//  * The FIR is split into P uniform partitions of block size B (FFT size 2*B,
//    latency fixed at ~10-12 ms regardless of IR length!).
//  * Per audio block of B samples: ONLY 1x Forward Real FFT (2*B) -> FDL complex
//    MAC across P partitions (AVX2+FMA) -> 1x Inverse Real FFT (2*B) -> overlap-add.
//  * Zero runtime IIR feedback state!
//  * No active bands & preamp 0 dB -> bit-identical pass-through (0 latency).
//  * No active bands & preamp != 0 -> scalar double multiply (0 FFT, 0 latency).
// Note      : Do NOT build with -ffast-math / /fp:fast.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(_MSC_VER)
#define PEQ_IVDEP __pragma(loop(ivdep))
#define PEQ_RESTRICT __restrict
#elif defined(__GNUC__)
#define PEQ_IVDEP _Pragma("GCC ivdep")
#define PEQ_RESTRICT __restrict__
#else
#define PEQ_IVDEP
#define PEQ_RESTRICT
#endif

namespace fb2k_peq64 {

// ---------------------------------------------------------------------------
// double-double arithmetic (~106 bit), used only during filter/twiddle design.
// ---------------------------------------------------------------------------
namespace dd {

struct DD {
    double hi, lo;
};

inline DD quick_two_sum(double a, double b) {
    const double s = a + b;
    return DD{s, b - (s - a)};
}
inline DD two_sum(double a, double b) {
    const double s = a + b;
    const double bb = s - a;
    return DD{s, (a - (s - bb)) + (b - bb)};
}
inline DD two_prod(double a, double b) {
    const double p = a * b;
    return DD{p, std::fma(a, b, -p)};
}
inline DD neg(DD a) { return DD{-a.hi, -a.lo}; }
inline DD add(DD a, DD b) {
    DD s = two_sum(a.hi, b.hi);
    const DD t = two_sum(a.lo, b.lo);
    s.lo += t.hi;
    s = quick_two_sum(s.hi, s.lo);
    s.lo += t.lo;
    return quick_two_sum(s.hi, s.lo);
}
inline DD sub(DD a, DD b) { return add(a, neg(b)); }
inline DD mul(DD a, DD b) {
    DD p = two_prod(a.hi, b.hi);
    p.lo += a.hi * b.lo + a.lo * b.hi;
    return quick_two_sum(p.hi, p.lo);
}
inline DD mul_d(DD a, double b) {
    DD p = two_prod(a.hi, b);
    p.lo += a.lo * b;
    return quick_two_sum(p.hi, p.lo);
}
inline DD div(DD a, DD b) {
    const double q1 = a.hi / b.hi;
    DD r = sub(a, mul_d(b, q1));
    const double q2 = r.hi / b.hi;
    r = sub(r, mul_d(b, q2));
    const double q3 = r.hi / b.hi;
    return add(quick_two_sum(q1, q2), DD{q3, 0.0});
}
inline DD sqrt(DD a) {
    if (a.hi <= 0.0) return DD{0.0, 0.0};
    const double x = 1.0 / std::sqrt(a.hi);
    const double ax = a.hi * x;
    const DD d = sub(a, two_prod(ax, ax));
    return add(DD{ax, 0.0}, DD{d.hi * (x * 0.5), 0.0});
}

static const DD kPi = {3.141592653589793116e+00, 1.224646799147353207e-16};
static const DD kHalfPi = {1.570796326794896558e+00, 6.123233995736766036e-17};
static const DD kLn2 = {6.931471805599452862e-01, 2.319046813846299558e-17};
static const DD kLn10 = {2.302585092994045901e+00, -2.170756223382249351e-16};

inline void sincos_halfpi(DD y, DD& s_out, DD& c_out) {
    const double q = std::nearbyint(y.hi);
    const DD r = sub(y, DD{q, 0.0});
    const DD th = mul(r, kHalfPi);
    const DD th2 = mul(th, th);
    DD sn = th, st = th;
    DD cs = DD{1.0, 0.0}, ct = DD{1.0, 0.0};
    for (int k = 1; k <= 18; ++k) {
        st = neg(div(mul(st, th2), DD{static_cast<double>(2 * k) * (2 * k + 1), 0.0}));
        sn = add(sn, st);
        ct = neg(div(mul(ct, th2), DD{static_cast<double>(2 * k - 1) * (2 * k), 0.0}));
        cs = add(cs, ct);
    }
    long long qi = static_cast<long long>(q) % 4;
    if (qi < 0) qi += 4;
    switch (qi) {
        case 0: s_out = sn; c_out = cs; break;
        case 1: s_out = cs; c_out = neg(sn); break;
        case 2: s_out = neg(sn); c_out = neg(cs); break;
        default: s_out = neg(cs); c_out = sn; break;
    }
}

inline void unit_root(std::size_t i, std::size_t n, double& c, double& s) {
    DD sn, cs;
    sincos_halfpi(div(DD{4.0 * static_cast<double>(i), 0.0}, DD{static_cast<double>(n), 0.0}), sn, cs);
    c = cs.hi;
    s = sn.hi;
}

inline DD tan_pi(DD x) {
    DD s, c;
    sincos_halfpi(mul_d(x, 2.0), s, c);
    return div(s, c);
}

inline DD exp_dd(DD x) {
    const double kd = std::nearbyint(x.hi / kLn2.hi);
    const int k = static_cast<int>(kd);
    const DD r = sub(x, mul_d(kLn2, kd));
    DD sum{1.0, 0.0}, term{1.0, 0.0};
    for (int n = 1; n <= 35; ++n) {
        term = div(mul(term, r), DD{static_cast<double>(n), 0.0});
        sum = add(sum, term);
        if (std::fabs(term.hi) < 1e-34) break;
    }
    return DD{std::ldexp(sum.hi, k), std::ldexp(sum.lo, k)};
}

inline DD pow10_dd(double x) {
    return exp_dd(mul_d(kLn10, x));
}

}  // namespace dd

// ---------------------------------------------------------------------------
// Power-of-2 Stockham autosort complex FFT (split-complex, AVX2+FMA).
// forward: exp(-i...), inverse: exp(+i...), both unnormalized, in place.
// ---------------------------------------------------------------------------
template <int P>
inline void butterfly_scalar(const double* ar, const double* ai, double* br, double* bi) {
    if constexpr (P == 2) {
        br[0] = ar[0] + ar[1];
        bi[0] = ai[0] + ai[1];
        br[1] = ar[0] - ar[1];
        bi[1] = ai[0] - ai[1];
    } else {
        const double t0r = ar[0] + ar[2], t0i = ai[0] + ai[2];
        const double t1r = ar[0] - ar[2], t1i = ai[0] - ai[2];
        const double t2r = ar[1] + ar[3], t2i = ai[1] + ai[3];
        const double t3r = ar[1] - ar[3], t3i = ai[1] - ai[3];
        br[0] = t0r + t2r;
        bi[0] = t0i + t2i;
        br[2] = t0r - t2r;
        bi[2] = t0i - t2i;
        br[1] = t1r + t3i;
        bi[1] = t1i - t3r;
        br[3] = t1r - t3i;
        bi[3] = t1i + t3r;
    }
}

#if defined(__AVX2__)
template <int P>
inline void butterfly_avx2(const __m256d* ar, const __m256d* ai, __m256d* br, __m256d* bi) {
    if constexpr (P == 2) {
        br[0] = _mm256_add_pd(ar[0], ar[1]);
        bi[0] = _mm256_add_pd(ai[0], ai[1]);
        br[1] = _mm256_sub_pd(ar[0], ar[1]);
        bi[1] = _mm256_sub_pd(ai[0], ai[1]);
    } else {
        const __m256d t0r = _mm256_add_pd(ar[0], ar[2]), t0i = _mm256_add_pd(ai[0], ai[2]);
        const __m256d t1r = _mm256_sub_pd(ar[0], ar[2]), t1i = _mm256_sub_pd(ai[0], ai[2]);
        const __m256d t2r = _mm256_add_pd(ar[1], ar[3]), t2i = _mm256_add_pd(ai[1], ai[3]);
        const __m256d t3r = _mm256_sub_pd(ar[1], ar[3]), t3i = _mm256_sub_pd(ai[1], ai[3]);
        br[0] = _mm256_add_pd(t0r, t2r);
        bi[0] = _mm256_add_pd(t0i, t2i);
        br[2] = _mm256_sub_pd(t0r, t2r);
        bi[2] = _mm256_sub_pd(t0i, t2i);
        br[1] = _mm256_add_pd(t1r, t3i);
        bi[1] = _mm256_sub_pd(t1i, t3r);
        br[3] = _mm256_sub_pd(t1r, t3i);
        bi[3] = _mm256_add_pd(t1i, t3r);
    }
}
#endif

template <int P>
static void stagePow2(std::size_t n, std::size_t s,
                      const double* PEQ_RESTRICT xr, const double* PEQ_RESTRICT xi,
                      double* PEQ_RESTRICT yr, double* PEQ_RESTRICT yi,
                      const double* PEQ_RESTRICT twr, const double* PEQ_RESTRICT twi) {
    const std::size_t m = n / P;
    for (std::size_t j = 0; j < m; ++j) {
        double wr[P], wi[P];
        wr[0] = 1.0;
        wi[0] = 0.0;
        for (int r = 1; r < P; ++r) {
            wr[r] = twr[j * (P - 1) + (r - 1)];
            wi[r] = twi[j * (P - 1) + (r - 1)];
        }
        const double* ar[P];
        const double* ai[P];
        double* br[P];
        double* bi[P];
        for (int t = 0; t < P; ++t) {
            ar[t] = xr + s * (j + t * m);
            ai[t] = xi + s * (j + t * m);
            br[t] = yr + s * (P * j + t);
            bi[t] = yi + s * (P * j + t);
        }
        std::size_t q = 0;
#if defined(__AVX2__)
        if (s >= 4) {
            __m256d vwr[P], vwi[P];
            for (int r = 1; r < P; ++r) {
                vwr[r] = _mm256_set1_pd(wr[r]);
                vwi[r] = _mm256_set1_pd(wi[r]);
            }
            for (; q + 4 <= s; q += 4) {
                __m256d a_r[P], a_i[P], b_r[P], b_i[P];
                for (int t = 0; t < P; ++t) {
                    a_r[t] = _mm256_loadu_pd(ar[t] + q);
                    a_i[t] = _mm256_loadu_pd(ai[t] + q);
                }
                butterfly_avx2<P>(a_r, a_i, b_r, b_i);
                _mm256_storeu_pd(br[0] + q, b_r[0]);
                _mm256_storeu_pd(bi[0] + q, b_i[0]);
                for (int r = 1; r < P; ++r) {
                    const __m256d rr = _mm256_fmsub_pd(b_r[r], vwr[r], _mm256_mul_pd(b_i[r], vwi[r]));
                    const __m256d ri = _mm256_fmadd_pd(b_r[r], vwi[r], _mm256_mul_pd(b_i[r], vwr[r]));
                    _mm256_storeu_pd(br[r] + q, rr);
                    _mm256_storeu_pd(bi[r] + q, ri);
                }
            }
        }
#endif
        PEQ_IVDEP
        for (; q < s; ++q) {
            double a_r[P], a_i[P], b_r[P], b_i[P];
            for (int t = 0; t < P; ++t) {
                a_r[t] = ar[t][q];
                a_i[t] = ai[t][q];
            }
            butterfly_scalar<P>(a_r, a_i, b_r, b_i);
            br[0][q] = b_r[0];
            bi[0][q] = b_i[0];
            for (int r = 1; r < P; ++r) {
                br[r][q] = b_r[r] * wr[r] - b_i[r] * wi[r];
                bi[r][q] = b_r[r] * wi[r] + b_i[r] * wr[r];
            }
        }
    }
}

class StockhamPow2Fft {
public:
    explicit StockhamPow2Fft(std::size_t n) : n_(n) {
        if (n == 0 || (n & (n - 1)) != 0) throw std::invalid_argument("StockhamPow2Fft: size must be power of 2");
        std::vector<int> f;
        std::size_t r = n;
        while (r % 4 == 0) { f.push_back(4); r /= 4; }
        if (r == 2) { f.push_back(2); r = 1; }

        std::vector<double> mr(n), mi(n);
        if (n >= 4 && (n % 4 == 0)) {
            const std::size_t q = n / 4;
            for (std::size_t i = 0; i <= q; ++i) {
                double c, s;
                dd::unit_root(i, n, c, s);
                mr[i] = c;
                mi[i] = -s;
            }
            for (std::size_t i = 1; i < q; ++i) {
                mr[q + i] = mi[i];
                mi[q + i] = -mr[i];
            }
            mr[2 * q] = -1.0;
            mi[2 * q] = 0.0;
            for (std::size_t i = 1; i < 2 * q; ++i) {
                mr[2 * q + i] = -mr[i];
                mi[2 * q + i] = -mi[i];
            }
        } else {
            for (std::size_t i = 0; i < n; ++i) {
                double c, s;
                dd::unit_root(i, n, c, s);
                mr[i] = c;
                mi[i] = -s;
            }
        }
        std::size_t cur = n, stride = 1;
        for (int p : f) {
            Stage st;
            st.p = p;
            st.n = cur;
            st.s = stride;
            const std::size_t m = cur / static_cast<std::size_t>(p);
            st.twr.resize(m * static_cast<std::size_t>(p - 1));
            st.twi.resize(m * static_cast<std::size_t>(p - 1));
            for (std::size_t j = 0; j < m; ++j) {
                for (int r2 = 1; r2 < p; ++r2) {
                    const std::size_t idx = (j * static_cast<std::size_t>(r2) * stride) & (n - 1);
                    st.twr[j * static_cast<std::size_t>(p - 1) + static_cast<std::size_t>(r2 - 1)] = mr[idx];
                    st.twi[j * static_cast<std::size_t>(p - 1) + static_cast<std::size_t>(r2 - 1)] = mi[idx];
                }
            }
            stages_.push_back(std::move(st));
            cur = m;
            stride *= static_cast<std::size_t>(p);
        }
    }

    std::size_t size() const { return n_; }

    void forward(double* re, double* im, double* sr, double* si) const {
        double* cr = re;
        double* ci = im;
        double* dr = sr;
        double* di = si;
        for (const Stage& st : stages_) {
            if (st.p == 4) stagePow2<4>(st.n, st.s, cr, ci, dr, di, st.twr.data(), st.twi.data());
            else           stagePow2<2>(st.n, st.s, cr, ci, dr, di, st.twr.data(), st.twi.data());
            std::swap(cr, dr);
            std::swap(ci, di);
        }
        if (cr != re) {
            std::memcpy(re, cr, n_ * sizeof(double));
            std::memcpy(im, ci, n_ * sizeof(double));
        }
    }

    void inverse(double* re, double* im, double* sr, double* si) const { forward(im, re, sr, si); }

private:
    struct Stage {
        int p = 0;
        std::size_t n = 0, s = 0;
        std::vector<double> twr, twi;
    };
    std::size_t n_;
    std::vector<Stage> stages_;
};

class RealPow2Fft {
public:
    struct Scratch {
        std::vector<double> zr, zi, sr, si;
    };

    explicit RealPow2Fft(std::size_t n) : n_(n), h_(n / 2), cfft_(n / 2), wr_(n / 2 + 1), wi_(n / 2 + 1) {
        if (n < 4 || (n & (n - 1)) != 0) throw std::invalid_argument("RealPow2Fft: size must be power of 2 >= 4");
        const std::size_t q = n / 4;
        for (std::size_t k = 0; k <= q; ++k) {
            double c, s;
            dd::unit_root(k, n, c, s);
            wr_[k] = c;
            wi_[k] = -s;
        }
        for (std::size_t k = 1; k <= q; ++k) {
            wr_[q + k] = -wr_[q - k];
            wi_[q + k] = wi_[q - k];
        }
    }

    Scratch makeScratch() const {
        Scratch sc;
        sc.zr.assign(h_, 0.0);
        sc.zi.assign(h_, 0.0);
        sc.sr.assign(h_, 0.0);
        sc.si.assign(h_, 0.0);
        return sc;
    }

    std::size_t size() const { return n_; }

    void forward(const double* x, double* Xr, double* Xi, Scratch& sc) const {
        for (std::size_t t = 0; t < h_; ++t) {
            sc.zr[t] = x[2 * t];
            sc.zi[t] = x[2 * t + 1];
        }
        cfft_.forward(sc.zr.data(), sc.zi.data(), sc.sr.data(), sc.si.data());
        for (std::size_t k = 0; k <= h_; ++k) {
            const std::size_t k1 = (k == h_) ? 0 : k;
            const std::size_t k2 = (k == 0 || k == h_) ? 0 : (h_ - k);
            const double ar = sc.zr[k1], ai = sc.zi[k1];
            const double br = sc.zr[k2], bi = -sc.zi[k2];
            const double er = 0.5 * (ar + br), ei = 0.5 * (ai + bi);
            const double dr = ar - br, di = ai - bi;
            const double orr = 0.5 * di, oi = -0.5 * dr;
            Xr[k] = er + wr_[k] * orr - wi_[k] * oi;
            Xi[k] = ei + wr_[k] * oi + wi_[k] * orr;
        }
    }

    void inverse(const double* Xr, const double* Xi, double* x, Scratch& sc) const {
        for (std::size_t k = 0; k < h_; ++k) {
            const std::size_t kk = h_ - k;
            const double xcr = Xr[kk], xci = -Xi[kk];
            const double er = Xr[k] + xcr, ei = Xi[k] + xci;
            const double dr = Xr[k] - xcr, di = Xi[k] - xci;
            const double orr = dr * wr_[k] + di * wi_[k];
            const double oi = di * wr_[k] - dr * wi_[k];
            sc.zr[k] = er - oi;
            sc.zi[k] = ei + orr;
        }
        cfft_.inverse(sc.zr.data(), sc.zi.data(), sc.sr.data(), sc.si.data());
        for (std::size_t t = 0; t < h_; ++t) {
            x[2 * t] = sc.zr[t];
            x[2 * t + 1] = sc.zi[t];
        }
    }

private:
    std::size_t n_, h_;
    StockhamPow2Fft cfft_;
    std::vector<double> wr_, wi_;
};

// ---------------------------------------------------------------------------
// EQ band specification and double-double minimum-phase prototype design.
// ---------------------------------------------------------------------------
enum class FilterType : uint32_t {
    PEQ = 0,
    LowShelf1 = 1,
    HighShelf1 = 2,
    LowShelf2 = 3,
    HighShelf2 = 4,
    LPF1 = 5,
    HPF1 = 6,
};

inline bool typeUsesGain(FilterType t) {
    return t != FilterType::LPF1 && t != FilterType::HPF1;
}
inline bool typeUsesQ(FilterType t) {
    return t == FilterType::PEQ || t == FilterType::LowShelf2 || t == FilterType::HighShelf2;
}

struct BandSpec {
    FilterType type = FilterType::PEQ;
    bool enabled = true;
    double freq_hz = 1000.0;
    double gain_db = 0.0;
    double q = 0.7071067811865476;
};

struct EqConfig {
    bool preamp_enabled = false;
    double preamp_db = 0.0;
    double tail_db = -300.0;  // target FIR decay floor: -180, -240, or -300 dB
    std::vector<BandSpec> bands;

    double effectivePreampDb() const {
        return (preamp_enabled && std::isfinite(preamp_db)) ? std::clamp(preamp_db, -60.0, 60.0) : 0.0;
    }
};

struct SosDD {
    dd::DD b0{1.0, 0.0}, b1{0.0, 0.0}, b2{0.0, 0.0};
    dd::DD a1{0.0, 0.0}, a2{0.0, 0.0};
    bool first_order = false;
    double max_pole_radius = 0.0;
};

inline bool isBandEffectivelyActive(const BandSpec& b, double fs) {
    if (!b.enabled) return false;
    if (!std::isfinite(b.freq_hz) || b.freq_hz <= 0.0 || b.freq_hz >= 0.499 * fs) return false;
    if (typeUsesGain(b.type)) {
        if (!std::isfinite(b.gain_db) || std::fabs(b.gain_db) == 0.0) return false;
    }
    if (typeUsesQ(b.type)) {
        if (!std::isfinite(b.q) || b.q <= 0.0) return false;
    }
    return true;
}

inline bool isConfigBypass(const EqConfig& cfg, double fs) {
    if (cfg.effectivePreampDb() != 0.0) return false;
    for (const BandSpec& b : cfg.bands) {
        if (isBandEffectivelyActive(b, fs)) return false;
    }
    return true;
}

inline double poleRadius(dd::DD a1, dd::DD a2) {
    using namespace dd;
    if (a2.hi == 0.0 && a2.lo == 0.0) return std::fabs(a1.hi);
    const DD disc = sub(mul(a1, a1), mul_d(a2, 4.0));
    if (disc.hi < 0.0) return std::sqrt(std::max(0.0, a2.hi));
    const DD sd = sqrt(disc);
    const DD r1 = mul_d(add(neg(a1), sd), 0.5);
    const DD r2 = mul_d(sub(neg(a1), sd), 0.5);
    return std::max(std::fabs(r1.hi), std::fabs(r2.hi));
}

inline SosDD makeBilinearSection(const BandSpec& b, double fs) {
    using namespace dd;
    const double fc = std::clamp(b.freq_hz, 1.0, 0.499 * fs);
    const double q_val = std::clamp(b.q, 0.05, 50.0);
    const double g_val = std::clamp(b.gain_db, -60.0, 60.0);

    const DD x = div(DD{fc, 0.0}, DD{fs, 0.0});
    const DD K = tan_pi(x);
    const DD K2 = mul(K, K);
    const DD one{1.0, 0.0};
    const DD two{2.0, 0.0};
    const DD A = pow10_dd(g_val / 40.0);
    const DD sqA = sqrt(A);
    const DD Q{q_val, 0.0};

    DD b0 = one, b1{0.0, 0.0}, b2{0.0, 0.0};
    DD a0 = one, a1{0.0, 0.0}, a2{0.0, 0.0};
    bool first_order = false;

    switch (b.type) {
        case FilterType::PEQ: {
            const DD kAQ = div(mul(K, A), Q);
            const DD k_AQ = div(K, mul(A, Q));
            b0 = add(add(one, kAQ), K2);
            b1 = mul(two, sub(K2, one));
            b2 = add(sub(one, kAQ), K2);
            a0 = add(add(one, k_AQ), K2);
            a1 = b1;
            a2 = add(sub(one, k_AQ), K2);
            break;
        }
        case FilterType::LowShelf1: {
            first_order = true;
            const DD KA = mul(K, A);
            const DD K_A = div(K, A);
            b0 = add(KA, one);
            b1 = sub(KA, one);
            a0 = add(K_A, one);
            a1 = sub(K_A, one);
            break;
        }
        case FilterType::HighShelf1: {
            first_order = true;
            const DD A2 = mul(A, A);
            const DD KA = mul(K, A);
            const DD K_A = div(K, A);
            b0 = mul(A2, add(K_A, one));
            b1 = mul(A2, sub(K_A, one));
            a0 = add(KA, one);
            a1 = sub(KA, one);
            break;
        }
        case FilterType::LowShelf2: {
            const DD AK2 = mul(A, K2);
            const DD sAK_Q = div(mul(sqA, K), Q);
            b0 = mul(A, add(add(AK2, sAK_Q), one));
            b1 = mul(A, mul(two, sub(AK2, one)));
            b2 = mul(A, add(sub(AK2, sAK_Q), one));
            a0 = add(add(K2, sAK_Q), A);
            a1 = mul(two, sub(K2, A));
            a2 = add(sub(K2, sAK_Q), A);
            break;
        }
        case FilterType::HighShelf2: {
            const DD AK2 = mul(A, K2);
            const DD sAK_Q = div(mul(sqA, K), Q);
            b0 = mul(A, add(add(K2, sAK_Q), A));
            b1 = mul(A, mul(two, sub(K2, A)));
            b2 = mul(A, add(sub(K2, sAK_Q), A));
            a0 = add(add(AK2, sAK_Q), one);
            a1 = mul(two, sub(AK2, one));
            a2 = add(sub(AK2, sAK_Q), one);
            break;
        }
        case FilterType::LPF1: {
            first_order = true;
            a0 = add(one, K);
            b0 = K;
            b1 = K;
            a1 = sub(K, one);
            break;
        }
        case FilterType::HPF1: {
            first_order = true;
            a0 = add(one, K);
            b0 = one;
            b1 = neg(one);
            a1 = sub(K, one);
            break;
        }
    }

    SosDD s;
    s.b0 = div(b0, a0);
    s.b1 = div(b1, a0);
    s.b2 = div(b2, a0);
    s.a1 = div(a1, a0);
    s.a2 = div(a2, a0);
    s.first_order = first_order;
    s.max_pole_radius = poleRadius(s.a1, s.a2);
    return s;
}

inline std::size_t chooseBlockSize(double fs) {
    // Fixed ~10.7-11.6 ms block latency regardless of IR length:
    //  44.1/48k -> 512 (FFT 1024), 88.2/96k -> 1024 (FFT 2048),
    //  176.4/192k -> 2048 (FFT 4096), 352.8/384k -> 4096 (FFT 8192).
    if (fs <= 64000.0) return 512;
    if (fs <= 128000.0) return 1024;
    if (fs <= 256000.0) return 2048;
    if (fs <= 512000.0) return 4096;
    return 8192;
}

// ---------------------------------------------------------------------------
// Immutable compiled UPOLS EQ core (shared across channels; 1x FFT -> FDL MAC -> 1x IFFT).
// ---------------------------------------------------------------------------
class MinPhaseEqCore {
public:
    // Up to 2,097,152 samples (~5.46 s @ 384 kHz, ~47.6 s @ 44.1 kHz) without truncation!
    static constexpr std::size_t kMaxFirLen = 2097152;

    MinPhaseEqCore(double fs, const EqConfig& cfg) : fs_(fs), bypass_(isConfigBypass(cfg, fs)) {
        if (bypass_) return;
        const double tail_db = std::clamp(cfg.tail_db, -320.0, -120.0);
        const double preamp_db = cfg.effectivePreampDb();

        std::vector<SosDD> sections;
        for (const BandSpec& b : cfg.bands) {
            if (!isBandEffectivelyActive(b, fs)) continue;
            sections.push_back(makeBilinearSection(b, fs));
        }

        if (sections.empty()) {
            preamp_only_ = true;
            preamp_lin_ = dd::pow10_dd(preamp_db / 20.0).hi;
            fir_len_ = 1;
            block_size_ = 0;
            n_fft_ = 0;
            num_partitions_ = 0;
            tail_rel_db_ = -320.0;
            active_bands_ = 0;
            return;
        }

        block_size_ = chooseBlockSize(fs);
        n_fft_ = 2 * block_size_;
        const std::size_t max_parts = std::max<std::size_t>(1, kMaxFirLen / block_size_);
        const std::size_t bins = n_fft_ / 2 + 1;
        const double target_ratio = std::pow(10.0, tail_db / 20.0);
        const double inv_n = 1.0 / static_cast<double>(n_fft_);

        fft_.reset(new RealPow2Fft(n_fft_));
        auto sc = fft_->makeScratch();

        // Evaluate the exact causal minimum-phase composite IR partition-by-partition in
        // double-double (~106-bit) arithmetic, stopping automatically once the actual
        // measured block peak stays below `target_ratio * global_peak` for 3 consecutive
        // partitions (~32 ms). Handles repeated poles (n*r^n) and large boosts exactly!
        const dd::DD gain = dd::pow10_dd(preamp_db / 20.0);
        std::vector<dd::DD> z1(sections.size(), dd::DD{0.0, 0.0});
        std::vector<dd::DD> z2(sections.size(), dd::DD{0.0, 0.0});
        std::vector<double> part(n_fft_, 0.0);
        std::vector<double> gr(bins), gi(bins);

        double global_peak = 0.0;
        std::vector<double> blk_peaks;
        int quiet_streak = 0;
        bool reached_target = false;

        for (std::size_t p = 0; p < max_parts; ++p) {
            double blk_peak = 0.0;
            for (std::size_t n = 0; n < block_size_; ++n) {
                dd::DD v = (p == 0 && n == 0) ? gain : dd::DD{0.0, 0.0};
                for (std::size_t si = 0; si < sections.size(); ++si) {
                    const SosDD& s = sections[si];
                    const dd::DD y = dd::add(dd::mul(s.b0, v), z1[si]);
                    if (s.first_order) {
                        z1[si] = dd::sub(dd::mul(s.b1, v), dd::mul(s.a1, y));
                    } else {
                        const dd::DD t1 = dd::sub(dd::mul(s.b1, v), dd::mul(s.a1, y));
                        const dd::DD t2 = dd::sub(dd::mul(s.b2, v), dd::mul(s.a2, y));
                        z1[si] = dd::add(t1, z2[si]);
                        z2[si] = t2;
                    }
                    v = y;
                }
                const double hv = v.hi;
                part[n] = hv;
                const double av = std::fabs(hv);
                if (av > blk_peak) blk_peak = av;
            }
            if (blk_peak > global_peak) global_peak = blk_peak;

            const bool is_last_cap = (p + 1 == max_parts);
            if (is_last_cap && global_peak > 0.0 && blk_peak > global_peak * target_ratio) {
                // Only if the IR still hasn't decayed after >5.4 s @ 384 kHz: smooth half-cosine
                // fade on this final partition so there is never a hard truncation edge.
                truncated_ = true;
                constexpr double kPi = 3.14159265358979323846;
                for (std::size_t n = 0; n < block_size_; ++n) {
                    const double w = 0.5 * (1.0 + std::cos(kPi * static_cast<double>(n) / static_cast<double>(block_size_)));
                    part[n] *= w;
                }
            }

            std::fill(part.begin() + static_cast<std::ptrdiff_t>(block_size_), part.end(), 0.0);
            fft_->forward(part.data(), gr.data(), gi.data(), sc);
            for (std::size_t k = 0; k < bins; ++k) {
                gr[k] *= inv_n;
                gi[k] *= inv_n;
            }
            gi[0] = 0.0;
            gi[bins - 1] = 0.0;
            part_gr_.insert(part_gr_.end(), gr.begin(), gr.end());
            part_gi_.insert(part_gi_.end(), gi.begin(), gi.end());
            ++num_partitions_;
            blk_peaks.push_back(blk_peak);

            if (global_peak > 0.0 && blk_peak <= global_peak * target_ratio) {
                ++quiet_streak;
                if (quiet_streak >= 3) {
                    reached_target = true;
                    break;
                }
            } else {
                quiet_streak = 0;
            }
        }

        // Trim trailing all-quiet guard partitions (keep 1 quiet partition as safety margin).
        if (reached_target && num_partitions_ > 2) {
            num_partitions_ -= 2;
            part_gr_.resize(num_partitions_ * bins);
            part_gi_.resize(num_partitions_ * bins);
            blk_peaks.resize(num_partitions_);
        }

        fir_len_ = num_partitions_ * block_size_;
        const double kept_tail_peak = blk_peaks.empty() ? 0.0 : blk_peaks.back();
        tail_rel_db_ = (global_peak > 0.0 && kept_tail_peak > 0.0)
                           ? (20.0 * std::log10(kept_tail_peak / global_peak))
                           : -320.0;
        active_bands_ = sections.size();
    }

    bool bypass() const { return bypass_; }
    bool preampOnly() const { return preamp_only_; }
    double preampLinear() const { return preamp_lin_; }
    double sampleRate() const { return fs_; }
    std::size_t firLen() const { return fir_len_; }
    std::size_t blockSize() const { return block_size_; }
    std::size_t hopIn() const { return block_size_; }
    std::size_t nFft() const { return n_fft_; }
    std::size_t numPartitions() const { return num_partitions_; }
    std::size_t activeBands() const { return active_bands_; }
    bool truncated() const { return truncated_; }
    double tailRelDb() const { return tail_rel_db_; }

    struct ChannelState {
        std::vector<double> bin;
        std::vector<double> fdl_r, fdl_i;  // P * bins ring buffer
        std::vector<double> yr, yi;
        std::vector<double> y;
        std::vector<double> overlap;       // B samples
        RealPow2Fft::Scratch sc;
        std::size_t fdl_pos = 0;
        std::size_t filled_parts = 0;
    };

    ChannelState makeChannelState() const {
        ChannelState cs;
        if (bypass_ || preamp_only_) return cs;
        const std::size_t bins = n_fft_ / 2 + 1;
        cs.bin.assign(n_fft_, 0.0);
        cs.fdl_r.assign(num_partitions_ * bins, 0.0);
        cs.fdl_i.assign(num_partitions_ * bins, 0.0);
        cs.yr.assign(bins, 0.0);
        cs.yi.assign(bins, 0.0);
        cs.y.assign(n_fft_, 0.0);
        cs.overlap.assign(block_size_, 0.0);
        cs.sc = fft_->makeScratch();
        cs.fdl_pos = 0;
        cs.filled_parts = 0;
        return cs;
    }

    void resetChannelState(ChannelState& cs) const {
        if (bypass_ || preamp_only_) return;
        std::fill(cs.bin.begin(), cs.bin.end(), 0.0);
        std::fill(cs.fdl_r.begin(), cs.fdl_r.end(), 0.0);
        std::fill(cs.fdl_i.begin(), cs.fdl_i.end(), 0.0);
        std::fill(cs.yr.begin(), cs.yr.end(), 0.0);
        std::fill(cs.yi.begin(), cs.yi.end(), 0.0);
        std::fill(cs.y.begin(), cs.y.end(), 0.0);
        std::fill(cs.overlap.begin(), cs.overlap.end(), 0.0);
        cs.fdl_pos = 0;
        cs.filled_parts = 0;
    }

    // Pre-warm a new channel state from a previous UPOLS channel state of the same blockSize,
    // copying recent FDL input spectra and reconstructing overlap_[0..B-1] so live preset
    // switching has zero cold-start transient.
    void warmStartChannelState(const MinPhaseEqCore& prev_core, const ChannelState& prev_cs, ChannelState& dst) const {
        if (bypass_ || preamp_only_ || prev_core.bypass_ || prev_core.preamp_only_) return;
        if (prev_core.block_size_ != block_size_) return;
        const std::size_t B = block_size_;
        const std::size_t P_old = prev_core.num_partitions_;
        const std::size_t P_new = num_partitions_;
        const std::size_t bins = n_fft_ / 2 + 1;
        const std::size_t copy_cnt = std::min(prev_cs.filled_parts, P_new);
        resetChannelState(dst);
        if (copy_cnt == 0) return;

        // Copy chronological past blocks: slot 0 = oldest (M - copy_cnt), slot copy_cnt-1 = M - 1.
        for (std::size_t i = 0; i < copy_cnt; ++i) {
            const std::size_t back = copy_cnt - i;  // back = copy_cnt .. 1
            const std::size_t old_slot = (prev_cs.fdl_pos + P_old - (back % P_old)) % P_old;
            std::memcpy(dst.fdl_r.data() + i * bins, prev_cs.fdl_r.data() + old_slot * bins, bins * sizeof(double));
            std::memcpy(dst.fdl_i.data() + i * bins, prev_cs.fdl_i.data() + old_slot * bins, bins * sizeof(double));
        }
        dst.filled_parts = copy_cnt;
        dst.fdl_pos = (copy_cnt == P_new) ? 0 : copy_cnt;

        // Reconstruct dst.overlap_[0..B-1] = tail y_{M-1}[B..2B-1] using reverse-order FMA.
        macSpectrumReverse(dst, copy_cnt - 1, copy_cnt);
        fft_->inverse(dst.yr.data(), dst.yi.data(), dst.y.data(), dst.sc);
        std::memcpy(dst.overlap.data(), dst.y.data() + B, B * sizeof(double));
    }

    // Process one block of cnt (<= B) samples:
    //   1x Forward Real FFT (2*B) -> reverse-order FDL MAC (small->large) -> 1x Inverse Real FFT (2*B) -> OLA.
    // Writes exactly B output samples to `out_block`.
    void processBlock(const double* seg, std::size_t cnt, ChannelState& cs, double* out_block) const {
        const std::size_t B = block_size_;
        const std::size_t P = num_partitions_;
        const std::size_t bins = n_fft_ / 2 + 1;

        std::memcpy(cs.bin.data(), seg, cnt * sizeof(double));
        std::fill(cs.bin.begin() + static_cast<std::ptrdiff_t>(cnt), cs.bin.end(), 0.0);

        const std::size_t slot = cs.fdl_pos;
        double* xr_cur = cs.fdl_r.data() + slot * bins;
        double* xi_cur = cs.fdl_i.data() + slot * bins;
        fft_->forward(cs.bin.data(), xr_cur, xi_cur, cs.sc);

        if (cs.filled_parts < P) ++cs.filled_parts;
        macSpectrumReverse(cs, slot, cs.filled_parts);
        fft_->inverse(cs.yr.data(), cs.yi.data(), cs.y.data(), cs.sc);

        for (std::size_t i = 0; i < B; ++i) {
            out_block[i] = cs.y[i] + cs.overlap[i];
        }
        std::memcpy(cs.overlap.data(), cs.y.data() + B, B * sizeof(double));
        cs.fdl_pos = (slot + 1 == P) ? 0 : (slot + 1);
    }

private:
    // Reverse-order (small->large: p = active_p-1 down to 0) AVX2+FMA complex MAC into (cs.yr, cs.yi).
    // Preserves ~8-9 dB more precision on long minimum-phase FIRs than forward order, at zero extra op cost.
    void macSpectrumReverse(ChannelState& cs, std::size_t cur_slot, std::size_t active_p) const {
        const std::size_t P = num_partitions_;
        const std::size_t bins = n_fft_ / 2 + 1;
        double* PEQ_RESTRICT yr = cs.yr.data();
        double* PEQ_RESTRICT yi = cs.yi.data();

        // Initialize with smallest partition p = active_p - 1.
        {
            const std::size_t p = active_p - 1;
            const std::size_t x_slot = (cur_slot >= p) ? (cur_slot - p) : (cur_slot + P - p);
            const double* PEQ_RESTRICT xr = cs.fdl_r.data() + x_slot * bins;
            const double* PEQ_RESTRICT xi = cs.fdl_i.data() + x_slot * bins;
            const double* PEQ_RESTRICT gr = part_gr_.data() + p * bins;
            const double* PEQ_RESTRICT gi = part_gi_.data() + p * bins;
            std::size_t k = 0;
#if defined(__AVX2__)
            for (; k + 4 <= bins; k += 4) {
                const __m256d vxr = _mm256_loadu_pd(xr + k);
                const __m256d vxi = _mm256_loadu_pd(xi + k);
                const __m256d vgr = _mm256_loadu_pd(gr + k);
                const __m256d vgi = _mm256_loadu_pd(gi + k);
                _mm256_storeu_pd(yr + k, _mm256_fmsub_pd(vxr, vgr, _mm256_mul_pd(vxi, vgi)));
                _mm256_storeu_pd(yi + k, _mm256_fmadd_pd(vxr, vgi, _mm256_mul_pd(vxi, vgr)));
            }
#endif
            for (; k < bins; ++k) {
                yr[k] = xr[k] * gr[k] - xi[k] * gi[k];
                yi[k] = xr[k] * gi[k] + xi[k] * gr[k];
            }
        }

        // Accumulate p = active_p - 2 down to 0.
        for (std::size_t p = active_p - 1; p-- > 0;) {
            const std::size_t x_slot = (cur_slot >= p) ? (cur_slot - p) : (cur_slot + P - p);
            const double* PEQ_RESTRICT xr = cs.fdl_r.data() + x_slot * bins;
            const double* PEQ_RESTRICT xi = cs.fdl_i.data() + x_slot * bins;
            const double* PEQ_RESTRICT gr = part_gr_.data() + p * bins;
            const double* PEQ_RESTRICT gi = part_gi_.data() + p * bins;
            std::size_t k = 0;
#if defined(__AVX2__)
            for (; k + 4 <= bins; k += 4) {
                const __m256d vxr = _mm256_loadu_pd(xr + k);
                const __m256d vxi = _mm256_loadu_pd(xi + k);
                const __m256d vgr = _mm256_loadu_pd(gr + k);
                const __m256d vgi = _mm256_loadu_pd(gi + k);
                __m256d vyr = _mm256_loadu_pd(yr + k);
                __m256d vyi = _mm256_loadu_pd(yi + k);
                vyr = _mm256_fmadd_pd(vxr, vgr, vyr);
                vyr = _mm256_fnmadd_pd(vxi, vgi, vyr);
                vyi = _mm256_fmadd_pd(vxr, vgi, vyi);
                vyi = _mm256_fmadd_pd(vxi, vgr, vyi);
                _mm256_storeu_pd(yr + k, vyr);
                _mm256_storeu_pd(yi + k, vyi);
            }
#endif
            for (; k < bins; ++k) {
                yr[k] += xr[k] * gr[k] - xi[k] * gi[k];
                yi[k] += xr[k] * gi[k] + xi[k] * gr[k];
            }
        }

        yi[0] = 0.0;
        yi[bins - 1] = 0.0;
    }

public:

    std::vector<double> process(const std::vector<double>& x) const {
        if (bypass_) return x;
        if (preamp_only_) {
            std::vector<double> out(x.size());
            for (std::size_t i = 0; i < x.size(); ++i) out[i] = x[i] * preamp_lin_;
            return out;
        }
        const std::size_t nin = x.size();
        const std::size_t B = block_size_;
        const std::size_t nblk = (nin + B - 1) / B;
        std::vector<double> out(nblk * B);
        ChannelState cs = makeChannelState();
        for (std::size_t b = 0; b < nblk; ++b) {
            const std::size_t s0 = b * B;
            const std::size_t cnt = std::min(B, nin - s0);
            processBlock(x.data() + s0, cnt, cs, out.data() + s0);
        }
        out.resize(nin);
        return out;
    }

private:
    double fs_ = 0.0;
    bool bypass_ = true;
    bool preamp_only_ = false;
    bool truncated_ = false;
    double preamp_lin_ = 1.0;
    double tail_rel_db_ = -320.0;
    std::size_t fir_len_ = 0;
    std::size_t block_size_ = 0;
    std::size_t n_fft_ = 0;
    std::size_t num_partitions_ = 0;
    std::size_t active_bands_ = 0;
    std::vector<double> part_gr_, part_gi_;
    std::unique_ptr<RealPow2Fft> fft_;
};

// ---------------------------------------------------------------------------
// Streaming single-channel UPOLS wrapper with click-free live crossfade support.
// Output without live preset switches is bit-identical to MinPhaseEqCore::process().
// Uses strictly bounded state (zero unbounded counters; exact sample conservation
// across arbitrary chunk splits, rapid live preset switches, and flush/reset).
// ---------------------------------------------------------------------------
class StreamingEq {
public:
    explicit StreamingEq(std::shared_ptr<const MinPhaseEqCore> core)
        : core_(std::move(core)), cs_(core_->makeChannelState()) {
        reset();
    }

    bool bypass() const { return core_->bypass() && !fading_; }
    bool isFading() const { return fading_; }
    std::size_t bufferedSamples() const { return incnt_; }
    const std::shared_ptr<const MinPhaseEqCore>& core() const { return core_; }

    void reset() {
        incnt_ = 0;
        clearFade();
        core_->resetChannelState(cs_);
        if (isFftCore(*core_)) {
            inbuf_.assign(core_->blockSize(), 0.0);
            blk_out_.assign(core_->blockSize(), 0.0);
        } else {
            inbuf_.clear();
            blk_out_.clear();
        }
    }

    // Seamlessly crossfade to `next_core` (same sample rate) over ~21 ms (2*B samples)
    // using a raised-cosine curve, warm-starting the new FDL when transitioning UPOLS -> UPOLS.
    // Preserves any buffered `inbuf_[0..incnt_-1]` samples across rapid re-entrant switches.
    void beginCrossfade(std::shared_ptr<const MinPhaseEqCore> next_core) {
        if (!next_core) throw std::invalid_argument("StreamingEq::beginCrossfade: null core");
        if (core_->sampleRate() > 0.0 && next_core->sampleRate() > 0.0 &&
            core_->sampleRate() != next_core->sampleRate()) {
            throw std::invalid_argument("StreamingEq::beginCrossfade: sample rate mismatch");
        }

        const bool new_fft = isFftCore(*next_core);
        const double new_gain = next_core->bypass() ? 1.0 : next_core->preampLinear();
        const double fs = (next_core->sampleRate() > 0.0)
                              ? next_core->sampleRate()
                              : ((core_->sampleRate() > 0.0) ? core_->sampleRate() : 48000.0);
        const std::size_t B = new_fft ? next_core->blockSize()
                                      : (isFftCore(*core_) ? core_->blockSize() : chooseBlockSize(fs));

        if (!fading_) {
            const bool old_fft = isFftCore(*core_);
            if (!old_fft && !new_fft) {
                fade_mode_ = FadeMode::ScalarToScalar;
                fade_old_gain_ = core_->bypass() ? 1.0 : core_->preampLinear();
                fade_new_gain_ = new_gain;
                core_ = std::move(next_core);
                fade_pos_ = 0;
                fade_len_ = std::max<std::size_t>(128, B);
                fading_ = (fade_old_gain_ != fade_new_gain_);
                return;
            }
            if (old_fft && new_fft) {
                fade_mode_ = FadeMode::FftToFft;
                fade_old_core_ = core_;
                fade_old_cs_ = std::move(cs_);
                core_ = std::move(next_core);
                cs_ = core_->makeChannelState();
                core_->warmStartChannelState(*fade_old_core_, fade_old_cs_, cs_);
                fade_old_blk_.assign(B, 0.0);
                blk_out_.assign(B, 0.0);
                fade_pos_ = 0;
                fade_len_ = 2 * B;
                fading_ = true;
                return;
            }
            if (!old_fft && new_fft) {
                fade_mode_ = FadeMode::ScalarToFft;
                fade_old_gain_ = core_->bypass() ? 1.0 : core_->preampLinear();
                core_ = std::move(next_core);
                cs_ = core_->makeChannelState();
                inbuf_.assign(B, 0.0);
                blk_out_.assign(B, 0.0);
                incnt_ = 0;
                fade_pos_ = 0;
                fade_len_ = 2 * B;
                fading_ = true;
                return;
            }
            // old_fft && !new_fft
            fade_mode_ = FadeMode::FftToScalar;
            fade_old_core_ = core_;
            fade_old_cs_ = std::move(cs_);
            fade_new_gain_ = new_gain;
            core_ = std::move(next_core);
            cs_ = MinPhaseEqCore::ChannelState{};
            fade_old_blk_.assign(B, 0.0);
            fade_pos_ = 0;
            fade_len_ = 2 * B;
            fading_ = true;
            return;
        }

        // Re-entrant crossfade while another crossfade is already active.
        // Never discard `inbuf_[0..incnt_-1]`!
        constexpr double kPi = 3.14159265358979323846;
        const double w_cur = (fade_len_ > 0 && fade_pos_ < fade_len_)
                                 ? 0.5 * (1.0 - std::cos(kPi * static_cast<double>(fade_pos_) / static_cast<double>(fade_len_)))
                                 : 1.0;

        switch (fade_mode_) {
            case FadeMode::ScalarToScalar: {
                const double g_cur = fade_old_gain_ * (1.0 - w_cur) + fade_new_gain_ * w_cur;
                if (!new_fft) {
                    fade_old_gain_ = g_cur;
                    fade_new_gain_ = new_gain;
                    core_ = std::move(next_core);
                    fade_pos_ = 0;
                    fade_len_ = std::max<std::size_t>(128, B);
                    fading_ = (fade_old_gain_ != fade_new_gain_);
                } else {
                    fade_mode_ = FadeMode::ScalarToFft;
                    fade_old_gain_ = g_cur;
                    core_ = std::move(next_core);
                    cs_ = core_->makeChannelState();
                    inbuf_.assign(B, 0.0);
                    blk_out_.assign(B, 0.0);
                    incnt_ = 0;
                    fade_pos_ = 0;
                    fade_len_ = 2 * B;
                    fading_ = true;
                }
                return;
            }
            case FadeMode::FftToFft: {
                if (w_cur >= 0.5) {
                    fade_old_core_ = std::move(core_);
                    fade_old_cs_ = std::move(cs_);
                }
                if (new_fft) {
                    core_ = std::move(next_core);
                    cs_ = core_->makeChannelState();
                    core_->warmStartChannelState(*fade_old_core_, fade_old_cs_, cs_);
                    fade_old_blk_.assign(B, 0.0);
                    blk_out_.assign(B, 0.0);
                    fade_mode_ = FadeMode::FftToFft;
                    fade_pos_ = 0;
                    fade_len_ = 2 * B;
                    fading_ = true;
                } else {
                    core_ = std::move(next_core);
                    cs_ = MinPhaseEqCore::ChannelState{};
                    fade_new_gain_ = new_gain;
                    fade_old_blk_.assign(B, 0.0);
                    fade_mode_ = FadeMode::FftToScalar;
                    fade_pos_ = 0;
                    fade_len_ = 2 * B;
                    fading_ = true;
                }
                return;
            }
            case FadeMode::ScalarToFft: {
                if (new_fft) {
                    if (w_cur >= 0.5 && cs_.filled_parts > 0) {
                        fade_old_core_ = std::move(core_);
                        fade_old_cs_ = std::move(cs_);
                        core_ = std::move(next_core);
                        cs_ = core_->makeChannelState();
                        core_->warmStartChannelState(*fade_old_core_, fade_old_cs_, cs_);
                        fade_old_blk_.assign(B, 0.0);
                        blk_out_.assign(B, 0.0);
                        fade_mode_ = FadeMode::FftToFft;
                    } else {
                        auto prev_core = std::move(core_);
                        auto prev_cs = std::move(cs_);
                        core_ = std::move(next_core);
                        cs_ = core_->makeChannelState();
                        if (prev_cs.filled_parts > 0) {
                            core_->warmStartChannelState(*prev_core, prev_cs, cs_);
                        }
                        blk_out_.assign(B, 0.0);
                        fade_mode_ = FadeMode::ScalarToFft;
                    }
                    fade_pos_ = 0;
                    fade_len_ = 2 * B;
                    fading_ = true;
                } else {
                    if (w_cur >= 0.5 && cs_.filled_parts > 0) {
                        fade_old_core_ = std::move(core_);
                        fade_old_cs_ = std::move(cs_);
                        core_ = std::move(next_core);
                        cs_ = MinPhaseEqCore::ChannelState{};
                        fade_new_gain_ = new_gain;
                        fade_old_blk_.assign(B, 0.0);
                        fade_mode_ = FadeMode::FftToScalar;
                        fade_pos_ = 0;
                        fade_len_ = 2 * B;
                        fading_ = true;
                    } else if (incnt_ == 0) {
                        core_ = std::move(next_core);
                        cs_ = MinPhaseEqCore::ChannelState{};
                        inbuf_.clear();
                        blk_out_.clear();
                        fade_new_gain_ = new_gain;
                        fade_mode_ = FadeMode::ScalarToScalar;
                        fade_pos_ = 0;
                        fade_len_ = std::max<std::size_t>(128, B);
                        fading_ = (fade_old_gain_ != fade_new_gain_);
                    } else {
                        // Partial block already buffered in `inbuf_`: finish the block cleanly
                        // while ramping scalar gain, then exit to zero-latency scalar at incnt_ == 0.
                        core_ = std::move(next_core);
                        cs_ = MinPhaseEqCore::ChannelState{};
                        fade_old_core_.reset();
                        fade_old_cs_ = MinPhaseEqCore::ChannelState{};
                        fade_old_blk_.clear();
                        fade_new_gain_ = new_gain;
                        fade_mode_ = FadeMode::BlockScalarToScalar;
                        fade_pos_ = 0;
                        fade_len_ = B;
                        fading_ = true;
                    }
                }
                return;
            }
            case FadeMode::FftToScalar: {
                if (!new_fft) {
                    core_ = std::move(next_core);
                    fade_new_gain_ = new_gain;
                    fade_pos_ = 0;
                    fade_len_ = 2 * B;
                    fading_ = true;
                } else {
                    core_ = std::move(next_core);
                    cs_ = core_->makeChannelState();
                    core_->warmStartChannelState(*fade_old_core_, fade_old_cs_, cs_);
                    fade_old_blk_.assign(B, 0.0);
                    blk_out_.assign(B, 0.0);
                    fade_mode_ = FadeMode::FftToFft;
                    fade_pos_ = 0;
                    fade_len_ = 2 * B;
                    fading_ = true;
                }
                return;
            }
            case FadeMode::BlockScalarToScalar: {
                const double g_cur = fade_old_gain_ * (1.0 - w_cur) + fade_new_gain_ * w_cur;
                if (!new_fft) {
                    core_ = std::move(next_core);
                    fade_old_gain_ = g_cur;
                    fade_new_gain_ = new_gain;
                    fade_pos_ = 0;
                    fade_len_ = B;
                    fading_ = true;
                } else {
                    core_ = std::move(next_core);
                    cs_ = core_->makeChannelState();
                    blk_out_.assign(B, 0.0);
                    fade_old_gain_ = g_cur;
                    fade_mode_ = FadeMode::ScalarToFft;
                    fade_pos_ = 0;
                    fade_len_ = 2 * B;
                    fading_ = true;
                }
                return;
            }
            case FadeMode::None:
                return;
        }
    }

    void push(const double* in, std::size_t n, std::vector<double>& out) {
        if (!fading_) {
            pushSteady(in, n, out);
            return;
        }
        if (fade_mode_ == FadeMode::ScalarToScalar) {
            constexpr double kPi = 3.14159265358979323846;
            const std::size_t old_sz = out.size();
            out.resize(old_sz + n);
            for (std::size_t i = 0; i < n; ++i) {
                double g = fade_new_gain_;
                if (fade_pos_ < fade_len_) {
                    const double w = 0.5 * (1.0 - std::cos(kPi * (static_cast<double>(fade_pos_) + 0.5) / static_cast<double>(fade_len_)));
                    g = fade_old_gain_ * (1.0 - w) + fade_new_gain_ * w;
                    ++fade_pos_;
                }
                out[old_sz + i] = in[i] * g;
            }
            if (fade_pos_ >= fade_len_) clearFade();
            return;
        }

        // Block-aligned crossfade modes: block size matches inbuf_.size().
        const std::size_t B = inbuf_.size();
        constexpr double kPi = 3.14159265358979323846;
        std::size_t pos = 0;
        while (pos < n) {
            if (!fading_) {
                pushSteady(in + pos, n - pos, out);
                return;
            }
            const std::size_t take = std::min(B - incnt_, n - pos);
            std::memcpy(inbuf_.data() + incnt_, in + pos, take * sizeof(double));
            incnt_ += take;
            pos += take;
            if (incnt_ == B) {
                const std::size_t base = out.size();
                out.resize(base + B);
                if (fade_mode_ == FadeMode::FftToFft) {
                    fade_old_core_->processBlock(inbuf_.data(), B, fade_old_cs_, fade_old_blk_.data());
                    core_->processBlock(inbuf_.data(), B, cs_, blk_out_.data());
                    for (std::size_t i = 0; i < B; ++i) {
                        const double w = 0.5 * (1.0 - std::cos(kPi * (static_cast<double>(fade_pos_ + i) + 0.5) / static_cast<double>(fade_len_)));
                        out[base + i] = fade_old_blk_[i] * (1.0 - w) + blk_out_[i] * w;
                    }
                } else if (fade_mode_ == FadeMode::ScalarToFft) {
                    core_->processBlock(inbuf_.data(), B, cs_, blk_out_.data());
                    for (std::size_t i = 0; i < B; ++i) {
                        const double w = 0.5 * (1.0 - std::cos(kPi * (static_cast<double>(fade_pos_ + i) + 0.5) / static_cast<double>(fade_len_)));
                        out[base + i] = (inbuf_[i] * fade_old_gain_) * (1.0 - w) + blk_out_[i] * w;
                    }
                } else if (fade_mode_ == FadeMode::FftToScalar) {
                    fade_old_core_->processBlock(inbuf_.data(), B, fade_old_cs_, fade_old_blk_.data());
                    for (std::size_t i = 0; i < B; ++i) {
                        const double w = 0.5 * (1.0 - std::cos(kPi * (static_cast<double>(fade_pos_ + i) + 0.5) / static_cast<double>(fade_len_)));
                        out[base + i] = fade_old_blk_[i] * (1.0 - w) + (inbuf_[i] * fade_new_gain_) * w;
                    }
                } else {  // BlockScalarToScalar
                    for (std::size_t i = 0; i < B; ++i) {
                        const double w = 0.5 * (1.0 - std::cos(kPi * (static_cast<double>(fade_pos_ + i) + 0.5) / static_cast<double>(fade_len_)));
                        const double g = fade_old_gain_ * (1.0 - w) + fade_new_gain_ * w;
                        out[base + i] = inbuf_[i] * g;
                    }
                }
                fade_pos_ += B;
                incnt_ = 0;
                if (fade_pos_ >= fade_len_) {
                    const bool ended_on_scalar =
                        (fade_mode_ == FadeMode::FftToScalar || fade_mode_ == FadeMode::BlockScalarToScalar);
                    clearFade();
                    if (ended_on_scalar) {
                        inbuf_.clear();
                        blk_out_.clear();
                    }
                }
            }
        }
    }

    void flush(std::vector<double>& out) {
        if (fading_) {
            if (incnt_ > 0 && fade_mode_ != FadeMode::ScalarToScalar) {
                constexpr double kPi = 3.14159265358979323846;
                const std::size_t remain = incnt_;
                const std::size_t base = out.size();
                out.resize(base + remain);
                if (fade_mode_ == FadeMode::FftToFft) {
                    fade_old_core_->processBlock(inbuf_.data(), remain, fade_old_cs_, fade_old_blk_.data());
                    core_->processBlock(inbuf_.data(), remain, cs_, blk_out_.data());
                    for (std::size_t i = 0; i < remain; ++i) {
                        const double w = (fade_pos_ + i < fade_len_)
                                             ? 0.5 * (1.0 - std::cos(kPi * (static_cast<double>(fade_pos_ + i) + 0.5) / static_cast<double>(fade_len_)))
                                             : 1.0;
                        out[base + i] = fade_old_blk_[i] * (1.0 - w) + blk_out_[i] * w;
                    }
                } else if (fade_mode_ == FadeMode::ScalarToFft) {
                    core_->processBlock(inbuf_.data(), remain, cs_, blk_out_.data());
                    for (std::size_t i = 0; i < remain; ++i) {
                        const double w = (fade_pos_ + i < fade_len_)
                                             ? 0.5 * (1.0 - std::cos(kPi * (static_cast<double>(fade_pos_ + i) + 0.5) / static_cast<double>(fade_len_)))
                                             : 1.0;
                        out[base + i] = (inbuf_[i] * fade_old_gain_) * (1.0 - w) + blk_out_[i] * w;
                    }
                } else if (fade_mode_ == FadeMode::FftToScalar) {
                    fade_old_core_->processBlock(inbuf_.data(), remain, fade_old_cs_, fade_old_blk_.data());
                    for (std::size_t i = 0; i < remain; ++i) {
                        const double w = (fade_pos_ + i < fade_len_)
                                             ? 0.5 * (1.0 - std::cos(kPi * (static_cast<double>(fade_pos_ + i) + 0.5) / static_cast<double>(fade_len_)))
                                             : 1.0;
                        out[base + i] = fade_old_blk_[i] * (1.0 - w) + (inbuf_[i] * fade_new_gain_) * w;
                    }
                } else {  // BlockScalarToScalar
                    for (std::size_t i = 0; i < remain; ++i) {
                        const double w = (fade_pos_ + i < fade_len_)
                                             ? 0.5 * (1.0 - std::cos(kPi * (static_cast<double>(fade_pos_ + i) + 0.5) / static_cast<double>(fade_len_)))
                                             : 1.0;
                        const double g = fade_old_gain_ * (1.0 - w) + fade_new_gain_ * w;
                        out[base + i] = inbuf_[i] * g;
                    }
                }
            }
            reset();
            return;
        }
        if (isFftCore(*core_) && incnt_ > 0) {
            core_->processBlock(inbuf_.data(), incnt_, cs_, blk_out_.data());
            out.insert(out.end(), blk_out_.begin(), blk_out_.begin() + static_cast<std::ptrdiff_t>(incnt_));
        }
        reset();
    }

private:
    enum class FadeMode { None, ScalarToScalar, FftToFft, ScalarToFft, FftToScalar, BlockScalarToScalar };

    static bool isFftCore(const MinPhaseEqCore& c) { return !c.bypass() && !c.preampOnly(); }

    void pushSteady(const double* in, std::size_t n, std::vector<double>& out) {
        if (core_->bypass()) {
            out.insert(out.end(), in, in + n);
            return;
        }
        if (core_->preampOnly()) {
            const double g = core_->preampLinear();
            const std::size_t old = out.size();
            out.resize(old + n);
            for (std::size_t i = 0; i < n; ++i) out[old + i] = in[i] * g;
            return;
        }
        const std::size_t B = core_->blockSize();
        std::size_t pos = 0;
        while (pos < n) {
            const std::size_t take = std::min(B - incnt_, n - pos);
            std::memcpy(inbuf_.data() + incnt_, in + pos, take * sizeof(double));
            incnt_ += take;
            pos += take;
            if (incnt_ == B) {
                core_->processBlock(inbuf_.data(), B, cs_, blk_out_.data());
                out.insert(out.end(), blk_out_.begin(), blk_out_.end());
                incnt_ = 0;
            }
        }
    }

    void clearFade() {
        fading_ = false;
        fade_mode_ = FadeMode::None;
        fade_old_core_.reset();
        fade_old_cs_ = MinPhaseEqCore::ChannelState{};
        fade_old_blk_.clear();
        fade_pos_ = 0;
        fade_len_ = 0;
    }

    std::shared_ptr<const MinPhaseEqCore> core_;
    MinPhaseEqCore::ChannelState cs_;
    std::vector<double> inbuf_, blk_out_;
    std::size_t incnt_ = 0;

    // Live crossfade state (empty / zero overhead when not fading).
    bool fading_ = false;
    FadeMode fade_mode_ = FadeMode::None;
    std::shared_ptr<const MinPhaseEqCore> fade_old_core_;
    MinPhaseEqCore::ChannelState fade_old_cs_;
    std::vector<double> fade_old_blk_;
    double fade_old_gain_ = 1.0;
    double fade_new_gain_ = 1.0;
    std::size_t fade_pos_ = 0;
    std::size_t fade_len_ = 0;
};

}  // namespace fb2k_peq64
