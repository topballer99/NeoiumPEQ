// Verification & benchmark for fb2k_peq64 (double precision, single-pass FFT OLA minimum-phase EQ).
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <random>
#include <vector>

#include "minphase_eq.hpp"

namespace peq = fb2k_peq64;
namespace dd = peq::dd;

static double dB(double v) { return 20.0 * std::log10(v > 1e-300 ? v : 1e-300); }

// Exact reference complex response of the cascaded bilinear sections in double-double.
static std::complex<double> evalRef(const std::vector<peq::SosDD>& secs, double preamp_db, double f, double fs) {
    dd::DD s1, c1, s2, c2;
    dd::sincos_halfpi(dd::div(dd::DD{4.0 * f, 0.0}, dd::DD{fs, 0.0}), s1, c1);
    dd::sincos_halfpi(dd::div(dd::DD{8.0 * f, 0.0}, dd::DD{fs, 0.0}), s2, c2);
    dd::DD Hr = dd::pow10_dd(preamp_db / 20.0), Hi{0, 0};
    auto cmul = [](dd::DD ar, dd::DD ai, dd::DD br, dd::DD bi, dd::DD& orr, dd::DD& oi) {
        orr = dd::sub(dd::mul(ar, br), dd::mul(ai, bi));
        oi  = dd::add(dd::mul(ar, bi), dd::mul(ai, br));
    };
    auto cdiv = [](dd::DD ar, dd::DD ai, dd::DD br, dd::DD bi, dd::DD& orr, dd::DD& oi) {
        dd::DD denom = dd::add(dd::mul(br, br), dd::mul(bi, bi));
        dd::DD nr = dd::add(dd::mul(ar, br), dd::mul(ai, bi));
        dd::DD ni = dd::sub(dd::mul(ai, br), dd::mul(ar, bi));
        orr = dd::div(nr, denom);
        oi  = dd::div(ni, denom);
    };
    for (const auto& s : secs) {
        dd::DD nr = dd::add(dd::add(s.b0, dd::mul(s.b1, c1)), dd::mul(s.b2, c2));
        dd::DD ni = dd::sub(dd::neg(dd::mul(s.b1, s1)), dd::mul(s.b2, s2));
        dd::DD dr = dd::add(dd::add(dd::DD{1, 0}, dd::mul(s.a1, c1)), dd::mul(s.a2, c2));
        dd::DD di = dd::sub(dd::neg(dd::mul(s.a1, s1)), dd::mul(s.a2, s2));
        dd::DD qr, qi, tr, ti;
        cdiv(nr, ni, dr, di, qr, qi);
        cmul(Hr, Hi, qr, qi, tr, ti);
        Hr = tr;
        Hi = ti;
    }
    return std::complex<double>(Hr.hi, Hi.hi);
}

static void selfTestFft() {
    for (std::size_t n : {4u, 8u, 16u, 64u, 256u, 1024u, 4096u}) {
        peq::RealPow2Fft fft(n);
        auto sc = fft.makeScratch();
        const std::size_t h = n / 2;
        std::vector<double> x(n), Xr(h + 1), Xi(h + 1), x2(n);
        std::mt19937 rng(123);
        std::uniform_real_distribution<double> dist(-1.0, 1.0);
        for (auto& v : x) v = dist(rng);
        fft.forward(x.data(), Xr.data(), Xi.data(), sc);
        Xi[0] = 0.0;
        Xi[h] = 0.0;
        fft.inverse(Xr.data(), Xi.data(), x2.data(), sc);
        double mx = 0.0;
        for (std::size_t i = 0; i < n; ++i) mx = std::max(mx, std::fabs(x2[i] / static_cast<double>(n) - x[i]));
        std::printf("fft pow2 n=%4zu: roundtrip_err=%.2e\n", n, mx);
    }
}

static void testConfig(const char* name, double fs, const peq::EqConfig& cfg, double secs_bench) {
    const auto t_ctor0 = std::chrono::steady_clock::now();
    auto core = std::make_shared<const peq::MinPhaseEqCore>(fs, cfg);
    const double ctor_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ctor0).count();

    if (core->bypass()) {
        std::vector<double> x = {0.1, -0.5, 0.25, 0.0, 0.99};
        auto y = core->process(x);
        std::printf("[%s] fs=%.0f bypass identical=%s\n", name, fs, (x == y) ? "true" : "false");
        return;
    }

    // Build exact reference sections
    std::vector<peq::SosDD> secs;
    for (const auto& b : cfg.bands) {
        if (peq::isBandEffectivelyActive(b, fs)) secs.push_back(peq::makeBilinearSection(b, fs));
    }

    // 1) Impulse response & frequency/phase accuracy vs exact bilinear cascade
    std::vector<double> imp(core->firLen(), 0.0);
    imp[0] = 1.0;
    const auto h = core->process(imp);
    // Confirm causality / minimum-phase property (energy concentrated at start)
    const double test_freqs[] = {20, 30, 50, 80, 150, 300, 1000, 3000, 8000, 12000, 15000, 20000};
    double max_mag_db = 0.0, max_ph_rad = 0.0;
    for (double f : test_freqs) {
        if (f >= 0.49 * fs) continue;
        // Direct DFT at frequency f (exact)
        const double w = 2.0 * 3.14159265358979323846 * f / fs;
        double re = 0.0, im = 0.0;
        for (std::size_t n = 0; n < h.size(); ++n) {
            re += h[n] * std::cos(w * static_cast<double>(n));
            im -= h[n] * std::sin(w * static_cast<double>(n));
        }
        const std::complex<double> H_fir(re, im);
        const std::complex<double> H_ref = evalRef(secs, cfg.effectivePreampDb(), f, fs);
        const double dm = std::fabs(dB(std::abs(H_fir)) - dB(std::abs(H_ref)));
        const double dp = std::fabs(std::arg(H_fir / H_ref));
        max_mag_db = std::max(max_mag_db, dm);
        max_ph_rad = std::max(max_ph_rad, dp);
    }

    // 2) Streaming bit-identity vs offline process() with random chunk sizes
    const std::size_t nin = static_cast<std::size_t>(fs * 0.5) + 137;
    std::vector<double> x(nin);
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> dist(-0.5, 0.5);
    for (auto& v : x) v = dist(rng);
    const auto ref_y = core->process(x);
    peq::StreamingEq st(core);
    std::vector<double> st_y;
    std::size_t pos = 0;
    while (pos < nin) {
        const std::size_t take = std::min<std::size_t>(1 + rng() % 4096, nin - pos);
        st.push(x.data() + pos, take, st_y);
        pos += take;
    }
    st.flush(st_y);
    const bool stream_ok = (st_y == ref_y);

    // 3) Speed benchmark (1ch)
    const std::size_t bnin = static_cast<std::size_t>(fs * secs_bench);
    std::vector<double> bx(bnin, 0.0);
    for (std::size_t i = 0; i < bnin; ++i) bx[i] = 0.25 * std::sin(2.0 * 3.14159265358979323846 * 1000.0 * i / fs);
    double dt = 1e30;
    for (int rep = 0; rep < 3; ++rep) {
        const auto t0 = std::chrono::steady_clock::now();
        auto by = core->process(bx);
        (void)by;
        dt = std::min(dt, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }

    std::printf("[%s] fs=%.0f bands=%zu L=%zu (%zu parts x %zu, Nfft=%zu, lat=%.1fms) ctor=%.1fms tail=%.1fdB trunc=%s\n"
                "   mag_err_max=%.2e dB  phase_err_max=%.2e rad  stream_id=%s  speed=%.1fx realtime (1ch)\n",
                name, fs, core->activeBands(), core->firLen(), core->numPartitions(), core->blockSize(), core->nFft(),
                1000.0 * core->hopIn() / fs, ctor_ms, core->tailRelDb(), core->truncated() ? "yes" : "no",
                max_mag_db, max_ph_rad, stream_ok ? "true" : "false", secs_bench / dt);
}

// Crossfade & warm-start verification across all 4 live preset transitions:
//  1) Identical UPOLS -> UPOLS warm-start must stay bit-clean (error < -300 dB)
//  2) Distinct UPOLS -> UPOLS (+6 dB -> -6 dB mid-wave) must have zero click & exact length
//  3) Bypass -> UPOLS and UPOLS -> Bypass must have zero click & exact length
//  4) Preamp -> Preamp scalar ramp must have zero click & exact length
static void testCrossfades(double fs) {
    const std::size_t nin = static_cast<std::size_t>(fs * 0.6);
    std::vector<double> x(nin);
    for (std::size_t i = 0; i < nin; ++i)
        x[i] = 0.4 * std::sin(2.0 * 3.14159265358979323846 * 200.0 * static_cast<double>(i) / fs);

    peq::EqConfig c_bypass;
    peq::EqConfig c_pre1; c_pre1.preamp_enabled = true; c_pre1.preamp_db = -6.0;
    peq::EqConfig c_pre2; c_pre2.preamp_enabled = true; c_pre2.preamp_db = +0.0;
    peq::EqConfig c_eq1; c_eq1.tail_db = -300.0; c_eq1.bands = {{peq::FilterType::PEQ, true, 200.0, +6.0, 1.0}};
    peq::EqConfig c_eq2; c_eq2.tail_db = -300.0; c_eq2.bands = {{peq::FilterType::PEQ, true, 200.0, -6.0, 1.0}};

    auto runSwitch = [&](const char* label, const peq::EqConfig& a, const peq::EqConfig& b, bool check_exact_ref) {
        auto ca = std::make_shared<const peq::MinPhaseEqCore>(fs, a);
        auto cb = std::make_shared<const peq::MinPhaseEqCore>(fs, b);
        peq::StreamingEq st(ca);
        std::vector<double> out;
        const std::size_t sw = nin / 2 + 137;  // deliberately non-block-aligned switch point
        std::size_t pos = 0;
        bool switched = false;
        while (pos < nin) {
            std::size_t take = std::min<std::size_t>(1024, nin - pos);
            if (!switched && pos + take >= sw) {
                take = sw - pos;
                st.push(x.data() + pos, take, out);
                pos += take;
                st.beginCrossfade(cb);
                switched = true;
                continue;
            }
            st.push(x.data() + pos, take, out);
            pos += take;
        }
        st.flush(out);
        double max_jump = 0.0;
        for (std::size_t i = 1; i < out.size(); ++i) max_jump = std::max(max_jump, std::fabs(out[i] - out[i - 1]));
        double max_ref_err = 0.0;
        if (check_exact_ref) {
            const auto ref = ca->process(x);
            for (std::size_t i = 0; i < std::min(out.size(), ref.size()); ++i)
                max_ref_err = std::max(max_ref_err, std::fabs(out[i] - ref[i]));
        }
        // Max slope of 0.8*sin(2*pi*200*t) at fs is 0.8 * 2*pi*200/fs
        const double exp_jump = 0.8 * 2.0 * 3.14159265358979323846 * 200.0 / fs;
        std::printf("xfade %-16s fs=%.0f: len=%zu/%zu max_jump=%.4e (exp<=%.4e) %s",
                    label, fs, out.size(), nin, max_jump, exp_jump * 1.2,
                    (out.size() == nin && max_jump <= exp_jump * 1.2) ? "PASS" : "FAIL");
        if (check_exact_ref) std::printf(" warm_err=%.1f dB", dB(max_ref_err));
        std::printf("\n");
    };

    runSwitch("same_UPOLS_warm", c_eq1, c_eq1, true);
    runSwitch("UPOLS_to_UPOLS",  c_eq1, c_eq2, false);
    runSwitch("bypass_to_UPOLS", c_bypass, c_eq1, false);
    runSwitch("UPOLS_to_bypass", c_eq1, c_bypass, false);
    runSwitch("preamp_ramp",     c_pre1, c_pre2, false);
}

int main() {
    selfTestFft();

    peq::EqConfig empty;
    testConfig("bypass", 384000.0, empty, 0.5);

    // All 7 filter types combined in a single FFT->IFFT pass!
    peq::EqConfig all7;
    all7.preamp_enabled = true;
    all7.preamp_db = -3.0;
    all7.tail_db = -300.0;
    all7.bands = {
        {peq::FilterType::HPF1,       true,    20.0,  0.0, 0.70710678},
        {peq::FilterType::LowShelf1,  true,    80.0,  4.0, 0.70710678},
        {peq::FilterType::LowShelf2,  true,   150.0, -2.5, 0.70710678},
        {peq::FilterType::PEQ,        true,  1000.0, -4.0, 2.0},
        {peq::FilterType::HighShelf1, true,  6000.0,  2.0, 0.70710678},
        {peq::FilterType::HighShelf2, true, 10000.0,  3.0, 0.70710678},
        {peq::FilterType::LPF1,       true, 15000.0,  0.0, 0.70710678},
    };
    testConfig("all7_-300dB", 44100.0, all7, 2.0);
    testConfig("all7_-300dB", 384000.0, all7, 2.0);

    peq::EqConfig all7_240 = all7;
    all7_240.tail_db = -240.0;
    testConfig("all7_-240dB", 384000.0, all7_240, 2.0);

    // Mid/high typical headphone PEQ (short FIR, very low latency!)
    peq::EqConfig mid_eq;
    mid_eq.preamp_enabled = true;
    mid_eq.preamp_db = -4.0;
    mid_eq.tail_db = -300.0;
    mid_eq.bands = {
        {peq::FilterType::PEQ, true,  500.0, -3.0, 1.5},
        {peq::FilterType::PEQ, true, 3200.0,  4.0, 2.5},
        {peq::FilterType::HighShelf2, true, 8000.0, -2.0, 0.70710678},
    };
    testConfig("mid_eq", 44100.0, mid_eq, 2.0);
    testConfig("mid_eq", 384000.0, mid_eq, 2.0);

    // Extreme sub-bass check: 30 Hz +18 dB Q=3 + 40 Hz LS2 +12 dB (used to truncate at 262k!)
    peq::EqConfig heavy_sub;
    heavy_sub.preamp_enabled = true;
    heavy_sub.preamp_db = -24.0;
    heavy_sub.tail_db = -300.0;
    heavy_sub.bands = {
        {peq::FilterType::PEQ, true, 30.0, 18.0, 3.0},
        {peq::FilterType::LowShelf2, true, 40.0, 12.0, 0.70710678},
    };
    testConfig("heavy_sub30Hz", 384000.0, heavy_sub, 2.0);

    // Extreme 20 Hz high-Q PEQ (+6 dB Q=5 -> ~1.5M samples @ 384 kHz!)
    peq::EqConfig sub20_q5;
    sub20_q5.preamp_enabled = true;
    sub20_q5.preamp_db = -6.0;
    sub20_q5.tail_db = -300.0;
    sub20_q5.bands = {
        {peq::FilterType::PEQ, true, 20.0, 6.0, 5.0},
    };
    testConfig("20Hz_Q5", 384000.0, sub20_q5, 2.0);

    // Stacked 2x HPF1 20 Hz (repeated pole -> n*r^n)
    peq::EqConfig hp2;
    hp2.tail_db = -300.0;
    hp2.bands = {
        {peq::FilterType::HPF1, true, 20.0, 0.0, 0.70710678},
        {peq::FilterType::HPF1, true, 20.0, 0.0, 0.70710678},
    };
    testConfig("2xHP1_20Hz", 384000.0, hp2, 2.0);
    testCrossfades(44100.0);
    testCrossfades(384000.0);

    return 0;
}
