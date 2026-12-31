// foobar2000 x64 DSP component: 64-bit float minimum-phase FIR multi-band EQ.
// Single-pass FFT overlap-add (all active bands merged into one composite minimum-phase FIR).
// Filter types: PEQ, Low/High Shelf (1st & 2nd), LPF (1st), HPF (1st).
// Zero active bands + 0 dB preamp -> bit-identical pass-through (zero latency).
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

#include <foobar2000/SDK/foobar2000.h>

#include "../src/minphase_eq.hpp"

static_assert(sizeof(audio_sample) == 8, "foo_dsp_neoium_peq requires x64 build (64-bit double audio_sample)");

#ifndef FB2K_DSP_UNIT_TEST
DECLARE_COMPONENT_VERSION(
    "Neoium PEQ",
    "0.2",
    "Double-precision minimum-phase FIR multi-band EQ using single-pass FFT overlap-add.\n"
    "Supports PEQ, Low/High Shelf (1st & 2nd), 1st-order LPF/HPF.\n"
    "All active bands are combined into one minimum-phase FIR (1x FFT -> IFFT per block).\n"
    "Bypassed identically when no bands are active and preamp is 0 dB."
);

VALIDATE_COMPONENT_FILENAME("foo_dsp_neoium_peq.dll");
#endif

namespace {

#define IDD_PEQ64_CONFIG   101
#define IDC_BAND_LIST      1001
#define IDC_BTN_ADD        1002
#define IDC_BTN_REMOVE     1003
#define IDC_BTN_UP         1004
#define IDC_BTN_DOWN       1005
#define IDC_BTN_CLEAR      1006
#define IDC_CHK_ENABLED    1010
#define IDC_CMB_TYPE       1011
#define IDC_EDIT_FREQ      1012
#define IDC_EDIT_GAIN      1013
#define IDC_EDIT_Q         1014
#define IDC_LBL_BAND_HINT  1015
#define IDC_CHK_PREAMP     1019
#define IDC_EDIT_PREAMP    1020
#define IDC_CMB_TAIL       1021
#define IDC_LBL_STATUS     1022
#define IDC_BTN_APPLY_ALL  1023

using fb2k_peq64::BandSpec;
using fb2k_peq64::EqConfig;
using fb2k_peq64::FilterType;

constexpr uint32_t kPresetVersion = 2;
constexpr uint32_t kMaxBands = 64;
constexpr unsigned kMaxChannels = 32;
constexpr size_t kProcessSliceFrames = 4096;
constexpr size_t kMaxEmitFrames = 4096;

// {C2E84A15-39B1-4F7D-8A62-91D4E7B50F83}
static constexpr GUID kDspGuid = {
    0xc2e84a15, 0x39b1, 0x4f7d, { 0x8a, 0x62, 0x91, 0xd4, 0xe7, 0xb5, 0x0f, 0x83 }
};

const wchar_t* kTypeNames[] = {
    L"PEQ",
    L"Low Shelf 1st",
    L"High Shelf 1st",
    L"Low Shelf 2nd",
    L"High Shelf 2nd",
    L"LPF 1st",
    L"HPF 1st",
};
const wchar_t* kTypeShort[] = {
    L"PEQ", L"LS1", L"HS1", L"LS2", L"HS2", L"LP1", L"HP1"
};
constexpr double kTailChoices[] = {-180.0, -240.0, -300.0};
const wchar_t* kTailNames[] = {L"-180 dB", L"-240 dB", L"-300 dB"};

bool validType(uint32_t t) { return t <= static_cast<uint32_t>(FilterType::HPF1); }

BandSpec sanitizeBand(BandSpec b) {
    if (!validType(static_cast<uint32_t>(b.type))) b.type = FilterType::PEQ;
    if (!std::isfinite(b.freq_hz)) b.freq_hz = 1000.0;
    b.freq_hz = std::clamp(b.freq_hz, 1.0, 190000.0);
    if (!std::isfinite(b.gain_db)) b.gain_db = 0.0;
    b.gain_db = std::clamp(b.gain_db, -60.0, 60.0);
    if (!std::isfinite(b.q)) b.q = 0.7071067811865476;
    b.q = std::clamp(b.q, 0.05, 50.0);
    return b;
}

EqConfig sanitizeConfig(EqConfig cfg) {
    if (!std::isfinite(cfg.preamp_db)) cfg.preamp_db = 0.0;
    cfg.preamp_db = std::clamp(cfg.preamp_db, -60.0, 60.0);
    if (!std::isfinite(cfg.tail_db)) cfg.tail_db = -300.0;
    cfg.tail_db = std::clamp(cfg.tail_db, -320.0, -120.0);
    if (cfg.bands.size() > kMaxBands) cfg.bands.resize(kMaxBands);
    for (auto& b : cfg.bands) b = sanitizeBand(b);
    return cfg;
}

void makePreset(const EqConfig& raw_cfg, dsp_preset& out) {
    const EqConfig cfg = sanitizeConfig(raw_cfg);
    dsp_preset_builder builder;
    builder << kPresetVersion;
    builder << static_cast<uint8_t>(cfg.preamp_enabled ? 1 : 0);
    builder << cfg.preamp_db;
    builder << cfg.tail_db;
    const uint32_t count = static_cast<uint32_t>(cfg.bands.size());
    builder << count;
    for (const BandSpec& b : cfg.bands) {
        builder << static_cast<uint32_t>(b.type);
        builder << static_cast<uint8_t>(b.enabled ? 1 : 0);
        builder << b.freq_hz;
        builder << b.gain_db;
        builder << b.q;
    }
    builder.finish(kDspGuid, out);
}

EqConfig parsePreset(const dsp_preset& in) {
    EqConfig cfg;
    try {
        dsp_preset_parser parser(in);
        uint32_t ver = 0;
        parser >> ver;
        if (ver != 1 && ver != kPresetVersion) return cfg;
        if (ver >= 2) {
            uint8_t pen = 0;
            parser >> pen;
            cfg.preamp_enabled = (pen != 0);
        }
        parser >> cfg.preamp_db;
        if (ver == 1) {
            cfg.preamp_enabled = (std::isfinite(cfg.preamp_db) && cfg.preamp_db != 0.0);
        }
        parser >> cfg.tail_db;
        uint32_t count = 0;
        parser >> count;
        if (count > kMaxBands) return EqConfig{};
        cfg.bands.reserve(count);
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t t = 0;
            uint8_t en = 1;
            BandSpec b;
            parser >> t >> en >> b.freq_hz >> b.gain_db >> b.q;
            if (!validType(t)) return EqConfig{};
            b.type = static_cast<FilterType>(t);
            b.enabled = (en != 0);
            cfg.bands.push_back(sanitizeBand(b));
        }
        return sanitizeConfig(cfg);
    } catch (const exception_io_data&) {
        return EqConfig{};
    } catch (const std::exception&) {
        return EqConfig{};
    }
}

bool readEditDouble(HWND hwnd, int id, double& out) {
    wchar_t buf[64] = {};
    GetDlgItemTextW(hwnd, id, buf, 63);
    wchar_t* end = nullptr;
    const double v = std::wcstod(buf, &end);
    if (end == buf || !std::isfinite(v)) return false;
    out = v;
    return true;
}

void setEditDouble(HWND hwnd, int id, double v, const wchar_t* fmt) {
    wchar_t buf[64];
    std::swprintf(buf, 64, fmt, v);
    SetDlgItemTextW(hwnd, id, buf);
}

void formatBandLine(const BandSpec& b, wchar_t* buf, std::size_t cap) {
    const wchar_t* state = b.enabled ? L"[ON]" : L"[OFF]";
    const wchar_t* tname = kTypeShort[static_cast<int>(b.type)];
    if (!fb2k_peq64::typeUsesGain(b.type)) {
        std::swprintf(buf, cap, L"%s\t%s\t%.2f Hz", state, tname, b.freq_hz);
    } else if (!fb2k_peq64::typeUsesQ(b.type)) {
        std::swprintf(buf, cap, L"%s\t%s\t%.2f Hz\t%+.2f dB", state, tname, b.freq_hz, b.gain_db);
    } else {
        std::swprintf(buf, cap, L"%s\t%s\t%.2f Hz\t%+.2f dB\tQ=%.3f", state, tname, b.freq_hz, b.gain_db, b.q);
    }
}

struct DialogState {
    EqConfig cfg;
    dsp_preset_edit_callback* callback = nullptr;
    dsp_preset_impl last_applied;
    int sel = -1;
    bool updating = false;
};

void updateFieldEnables(HWND hwnd, const DialogState* st) {
    const bool has_sel = (st->sel >= 0 && st->sel < static_cast<int>(st->cfg.bands.size()));
    EnableWindow(GetDlgItem(hwnd, IDC_BTN_REMOVE), has_sel);
    EnableWindow(GetDlgItem(hwnd, IDC_BTN_UP), has_sel && st->sel > 0);
    EnableWindow(GetDlgItem(hwnd, IDC_BTN_DOWN), has_sel && st->sel + 1 < static_cast<int>(st->cfg.bands.size()));
    EnableWindow(GetDlgItem(hwnd, IDC_BTN_CLEAR), !st->cfg.bands.empty());
    EnableWindow(GetDlgItem(hwnd, IDC_CHK_ENABLED), has_sel);
    EnableWindow(GetDlgItem(hwnd, IDC_CMB_TYPE), has_sel);
    EnableWindow(GetDlgItem(hwnd, IDC_EDIT_FREQ), has_sel);
    if (has_sel) {
        const FilterType t = static_cast<FilterType>(SendDlgItemMessageW(hwnd, IDC_CMB_TYPE, CB_GETCURSEL, 0, 0));
        const bool use_gain = fb2k_peq64::typeUsesGain(t);
        const bool use_q = fb2k_peq64::typeUsesQ(t);
        EnableWindow(GetDlgItem(hwnd, IDC_EDIT_GAIN), use_gain);
        EnableWindow(GetDlgItem(hwnd, IDC_EDIT_Q), use_q);
        const wchar_t* hint = L"";
        if (!use_gain) hint = L"1st-order: -6 dB/oct (-3 dB at Freq)";
        else if (!use_q) hint = L"1st-order shelf (half gain at Freq)";
        else if (t == FilterType::LowShelf2 || t == FilterType::HighShelf2) hint = L"2nd-order shelf (Butterworth Q=0.7071)";
        else hint = L"2nd-order peaking EQ";
        SetDlgItemTextW(hwnd, IDC_LBL_BAND_HINT, hint);
    } else {
        EnableWindow(GetDlgItem(hwnd, IDC_EDIT_GAIN), FALSE);
        EnableWindow(GetDlgItem(hwnd, IDC_EDIT_Q), FALSE);
        SetDlgItemTextW(hwnd, IDC_LBL_BAND_HINT, L"Click Add to create a band");
    }
    EnableWindow(GetDlgItem(hwnd, IDC_EDIT_PREAMP), st->cfg.preamp_enabled);
}

void refreshStatus(HWND hwnd, const DialogState* st) {
    std::size_t active = 0;
    double r_max = 0.0;
    for (const auto& b : st->cfg.bands) {
        if (fb2k_peq64::isBandEffectivelyActive(b, 384000.0)) {
            ++active;
            r_max = std::max(r_max, fb2k_peq64::makeBilinearSection(b, 384000.0).max_pole_radius);
        }
    }
    const double eff_preamp = st->cfg.effectivePreampDb();
    wchar_t buf[160];
    if (active == 0 && eff_preamp == 0.0) {
        std::swprintf(buf, 160, L"Bypass (no active bands, preamp off/0 dB, 0 ms latency)");
    } else if (active == 0) {
        std::swprintf(buf, 160, L"Preamp only (%+.2f dB, 0 active bands, 0 ms latency)", eff_preamp);
    } else {
        const std::size_t B = fb2k_peq64::chooseBlockSize(384000.0);
        std::size_t est_L = B;
        if (r_max > 1e-6 && r_max < 1.0) {
            const double target_lin = st->cfg.tail_db * (std::log(10.0) / 20.0);
            const double total = std::ceil(target_lin / std::log(r_max));
            est_L = std::min<std::size_t>(fb2k_peq64::MinPhaseEqCore::kMaxFirLen,
                                           std::max<std::size_t>(B, static_cast<std::size_t>(total)));
        }
        const std::size_t est_P = (est_L + B - 1) / B;
        std::swprintf(buf, 160, L"Active: %zu | @384k: ~%zu parts x %zu (FFT %zu, fixed lat %.1f ms)",
                      active, est_P, B, 2 * B, 1000.0 * static_cast<double>(B) / 384000.0);
    }
    SetDlgItemTextW(hwnd, IDC_LBL_STATUS, buf);
}

void refreshList(HWND hwnd, DialogState* st) {
    HWND lb = GetDlgItem(hwnd, IDC_BAND_LIST);
    SendMessageW(lb, LB_RESETCONTENT, 0, 0);
    wchar_t line[128];
    for (const auto& b : st->cfg.bands) {
        formatBandLine(b, line, 128);
        SendMessageW(lb, LB_ADDSTRING, 0, reinterpret_cast<LPARAM>(line));
    }
    if (st->sel >= static_cast<int>(st->cfg.bands.size())) st->sel = static_cast<int>(st->cfg.bands.size()) - 1;
    if (st->sel >= 0) SendMessageW(lb, LB_SETCURSEL, st->sel, 0);
    refreshStatus(hwnd, st);
}

void loadEditorFromSel(HWND hwnd, DialogState* st) {
    st->updating = true;
    if (st->sel >= 0 && st->sel < static_cast<int>(st->cfg.bands.size())) {
        const BandSpec& b = st->cfg.bands[static_cast<std::size_t>(st->sel)];
        CheckDlgButton(hwnd, IDC_CHK_ENABLED, b.enabled ? BST_CHECKED : BST_UNCHECKED);
        SendDlgItemMessageW(hwnd, IDC_CMB_TYPE, CB_SETCURSEL, static_cast<WPARAM>(b.type), 0);
        setEditDouble(hwnd, IDC_EDIT_FREQ, b.freq_hz, L"%.2f");
        setEditDouble(hwnd, IDC_EDIT_GAIN, b.gain_db, L"%.2f");
        setEditDouble(hwnd, IDC_EDIT_Q, b.q, L"%.4f");
    } else {
        CheckDlgButton(hwnd, IDC_CHK_ENABLED, BST_UNCHECKED);
        SetDlgItemTextW(hwnd, IDC_EDIT_FREQ, L"");
        SetDlgItemTextW(hwnd, IDC_EDIT_GAIN, L"");
        SetDlgItemTextW(hwnd, IDC_EDIT_Q, L"");
    }
    updateFieldEnables(hwnd, st);
    st->updating = false;
}

void commitEditorToSel(HWND hwnd, DialogState* st, bool restore_sel = true) {
    if (st->updating || st->sel < 0 || st->sel >= static_cast<int>(st->cfg.bands.size())) return;
    BandSpec& b = st->cfg.bands[static_cast<std::size_t>(st->sel)];
    b.enabled = (IsDlgButtonChecked(hwnd, IDC_CHK_ENABLED) == BST_CHECKED);
    const int ti = static_cast<int>(SendDlgItemMessageW(hwnd, IDC_CMB_TYPE, CB_GETCURSEL, 0, 0));
    if (ti >= 0 && validType(static_cast<uint32_t>(ti))) b.type = static_cast<FilterType>(ti);
    double v = 0.0;
    if (readEditDouble(hwnd, IDC_EDIT_FREQ, v)) b.freq_hz = v;
    if (readEditDouble(hwnd, IDC_EDIT_GAIN, v)) b.gain_db = v;
    if (readEditDouble(hwnd, IDC_EDIT_Q, v)) b.q = v;
    b = sanitizeBand(b);

    wchar_t line[128];
    formatBandLine(b, line, 128);
    HWND lb = GetDlgItem(hwnd, IDC_BAND_LIST);
    SendMessageW(lb, LB_DELETESTRING, st->sel, 0);
    SendMessageW(lb, LB_INSERTSTRING, st->sel, reinterpret_cast<LPARAM>(line));
    if (restore_sel) SendMessageW(lb, LB_SETCURSEL, st->sel, 0);
    refreshStatus(hwnd, st);
}

void commitGlobals(HWND hwnd, DialogState* st) {
    st->cfg.preamp_enabled = (IsDlgButtonChecked(hwnd, IDC_CHK_PREAMP) == BST_CHECKED);
    double p = 0.0;
    if (readEditDouble(hwnd, IDC_EDIT_PREAMP, p)) st->cfg.preamp_db = std::clamp(p, -60.0, 60.0);
    const int ti = static_cast<int>(SendDlgItemMessageW(hwnd, IDC_CMB_TAIL, CB_GETCURSEL, 0, 0));
    if (ti >= 0 && ti < static_cast<int>(std::size(kTailChoices))) st->cfg.tail_db = kTailChoices[ti];
}

void applyPresetLive(HWND hwnd, DialogState* st) {
    commitEditorToSel(hwnd, st);
    commitGlobals(hwnd, st);
    loadEditorFromSel(hwnd, st);
    setEditDouble(hwnd, IDC_EDIT_PREAMP, st->cfg.preamp_db, L"%.2f");
    refreshStatus(hwnd, st);
    if (st->callback) {
        makePreset(st->cfg, st->last_applied);
        st->callback->on_preset_changed(st->last_applied);
    }
}

INT_PTR CALLBACK ConfigDlgProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    auto* st = reinterpret_cast<DialogState*>(GetWindowLongPtrW(hwnd, DWLP_USER));
    switch (msg) {
        case WM_INITDIALOG: {
            st = reinterpret_cast<DialogState*>(lp);
            SetWindowLongPtrW(hwnd, DWLP_USER, reinterpret_cast<LONG_PTR>(st));
            {
                const int tabs[4] = { 30, 62, 126, 184 };
                SendDlgItemMessageW(hwnd, IDC_BAND_LIST, LB_SETTABSTOPS, 4, reinterpret_cast<LPARAM>(tabs));
            }
            HWND ct = GetDlgItem(hwnd, IDC_CMB_TYPE);
            for (const wchar_t* s : kTypeNames) SendMessageW(ct, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(s));
            HWND ctail = GetDlgItem(hwnd, IDC_CMB_TAIL);
            int tsel = 2;
            for (int i = 0; i < static_cast<int>(std::size(kTailNames)); ++i) {
                SendMessageW(ctail, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(kTailNames[i]));
                if (std::fabs(st->cfg.tail_db - kTailChoices[i]) < 1.0) tsel = i;
            }
            SendMessageW(ctail, CB_SETCURSEL, tsel, 0);
            CheckDlgButton(hwnd, IDC_CHK_PREAMP, st->cfg.preamp_enabled ? BST_CHECKED : BST_UNCHECKED);
            setEditDouble(hwnd, IDC_EDIT_PREAMP, st->cfg.preamp_db, L"%.2f");
            st->sel = st->cfg.bands.empty() ? -1 : 0;
            refreshList(hwnd, st);
            loadEditorFromSel(hwnd, st);
            return TRUE;
        }
        case WM_COMMAND: {
            if (!st) break;
            const int id = LOWORD(wp);
            const int code = HIWORD(wp);
            if (id == IDC_BAND_LIST && code == LBN_SELCHANGE) {
                const int new_sel = static_cast<int>(SendDlgItemMessageW(hwnd, IDC_BAND_LIST, LB_GETCURSEL, 0, 0));
                if (new_sel != st->sel) {
                    commitEditorToSel(hwnd, st, false);
                    st->sel = new_sel;
                    SendDlgItemMessageW(hwnd, IDC_BAND_LIST, LB_SETCURSEL, st->sel, 0);
                    loadEditorFromSel(hwnd, st);
                }
                return TRUE;
            }
            if (id == IDC_CMB_TYPE && code == CBN_SELCHANGE) {
                commitEditorToSel(hwnd, st);
                updateFieldEnables(hwnd, st);
                return TRUE;
            }
            if (id == IDC_CHK_ENABLED && code == BN_CLICKED) {
                commitEditorToSel(hwnd, st);
                return TRUE;
            }
            if ((id == IDC_EDIT_FREQ || id == IDC_EDIT_GAIN || id == IDC_EDIT_Q) && code == EN_KILLFOCUS) {
                commitEditorToSel(hwnd, st);
                return TRUE;
            }
            if (id == IDC_CHK_PREAMP && code == BN_CLICKED) {
                commitGlobals(hwnd, st);
                updateFieldEnables(hwnd, st);
                refreshStatus(hwnd, st);
                return TRUE;
            }
            if (id == IDC_CMB_TAIL && code == CBN_SELCHANGE) {
                commitGlobals(hwnd, st);
                refreshStatus(hwnd, st);
                return TRUE;
            }
            if (id == IDC_EDIT_PREAMP && code == EN_KILLFOCUS) {
                commitGlobals(hwnd, st);
                refreshStatus(hwnd, st);
                return TRUE;
            }
            if (id == IDC_BTN_APPLY_ALL && code == BN_CLICKED) {
                applyPresetLive(hwnd, st);
                return TRUE;
            }
            if (id == IDC_BTN_ADD) {
                commitEditorToSel(hwnd, st);
                commitGlobals(hwnd, st);
                if (st->cfg.bands.size() < kMaxBands) {
                    BandSpec b;
                    b.type = FilterType::PEQ;
                    b.enabled = true;
                    b.freq_hz = 1000.0;
                    b.gain_db = 0.0;
                    b.q = 1.0;
                    st->cfg.bands.push_back(b);
                    st->sel = static_cast<int>(st->cfg.bands.size()) - 1;
                    refreshList(hwnd, st);
                    loadEditorFromSel(hwnd, st);
                }
                return TRUE;
            }
            if (id == IDC_BTN_REMOVE && st->sel >= 0 && st->sel < static_cast<int>(st->cfg.bands.size())) {
                commitGlobals(hwnd, st);
                st->cfg.bands.erase(st->cfg.bands.begin() + st->sel);
                refreshList(hwnd, st);
                loadEditorFromSel(hwnd, st);
                return TRUE;
            }
            if (id == IDC_BTN_UP && st->sel > 0) {
                commitEditorToSel(hwnd, st);
                std::swap(st->cfg.bands[static_cast<std::size_t>(st->sel)],
                          st->cfg.bands[static_cast<std::size_t>(st->sel - 1)]);
                --st->sel;
                refreshList(hwnd, st);
                loadEditorFromSel(hwnd, st);
                return TRUE;
            }
            if (id == IDC_BTN_DOWN && st->sel >= 0 && st->sel + 1 < static_cast<int>(st->cfg.bands.size())) {
                commitEditorToSel(hwnd, st);
                std::swap(st->cfg.bands[static_cast<std::size_t>(st->sel)],
                          st->cfg.bands[static_cast<std::size_t>(st->sel + 1)]);
                ++st->sel;
                refreshList(hwnd, st);
                loadEditorFromSel(hwnd, st);
                return TRUE;
            }
            if (id == IDC_BTN_CLEAR) {
                commitGlobals(hwnd, st);
                st->cfg.bands.clear();
                st->sel = -1;
                refreshList(hwnd, st);
                loadEditorFromSel(hwnd, st);
                return TRUE;
            }
            if (id == IDOK) {
                applyPresetLive(hwnd, st);
                EndDialog(hwnd, IDOK);
                return TRUE;
            }
            if (id == IDCANCEL) {
                EndDialog(hwnd, IDCANCEL);
                return TRUE;
            }
            break;
        }
    }
    return FALSE;
}

class dsp_peq64 : public dsp_impl_base_t<dsp_v3> {
public:
    explicit dsp_peq64(const dsp_preset& in) : cfg_(parsePreset(in)) {}

    bool apply_preset(const dsp_preset& p_data) override {
        if (p_data.get_owner() != kDspGuid) return false;
        try {
            const EqConfig next_cfg = parsePreset(p_data);
            if (active_sr_ == 0 || streams_.empty()) {
                cfg_ = next_cfg;
                core_.reset();
                core_sr_ = 0;
                streams_.clear();
                return true;
            }
            auto next_core = std::make_shared<const fb2k_peq64::MinPhaseEqCore>(static_cast<double>(active_sr_), next_cfg);
            cfg_ = next_cfg;
            core_ = next_core;
            core_sr_ = active_sr_;
            for (auto& s : streams_) s.beginCrossfade(next_core);
            return true;
        } catch (const std::exception& e) {
            console::printf("Neoium PEQ: apply_preset error: %s", e.what());
            return false;
        } catch (...) {
            console::error("Neoium PEQ: apply_preset unknown error");
            return false;
        }
    }

    static GUID g_get_guid() { return kDspGuid; }
    static void g_get_name(pfc::string_base& out) { out = "Neoium PEQ"; }
    static bool g_get_default_preset(dsp_preset& out) {
        makePreset(EqConfig{}, out);
        return true;
    }
    static bool g_have_config_popup() { return true; }
    static void g_show_config_popup(const dsp_preset& data, HWND parent, dsp_preset_edit_callback& callback) {
        DialogState st;
        st.cfg = parsePreset(data);
        st.callback = &callback;
        st.last_applied = data;
        HINSTANCE hinst = core_api::get_my_instance();
        if (DialogBoxParamW(hinst, MAKEINTRESOURCEW(IDD_PEQ64_CONFIG), parent, ConfigDlgProc,
                            reinterpret_cast<LPARAM>(&st)) != IDOK) {
            callback.on_preset_changed(st.last_applied);
        }
    }

    bool on_chunk(audio_chunk* chunk, abort_callback& p_abort) override {
        if (!chunk || chunk->is_empty() || !chunk->is_valid()) return false;
        const audio_sample* src = chunk->get_data();
        if (!src) return false;

        const unsigned sr = chunk->get_sample_rate();
        const unsigned ch = chunk->get_channels();
        const size_t frames = chunk->get_sample_count();
        const unsigned ch_cfg = chunk->get_channel_config();

        // Pass through untouched if sample rate/channel count out of bounds, OR steady-state bypass (not fading).
        const bool is_fading = (!streams_.empty() && streams_[0].isFading());
        if (sr < 8000 || sr > 768000 || ch > kMaxChannels) {
            if (active_sr_ != 0) {
                try {
                    flushToOutput();
                } catch (const exception_aborted&) {
                    resetState();
                    throw;
                } catch (const std::exception& e) {
                    console::printf("Neoium PEQ: flush error: %s", e.what());
                } catch (...) {
                    console::error("Neoium PEQ: unknown flush error");
                }
                resetState();
            }
            return true;
        }
        if (!is_fading && fb2k_peq64::isConfigBypass(cfg_, static_cast<double>(sr))) {
            // Track active_sr_/active_ch_ cleanly so a subsequent live apply_preset() can crossfade from bypass.
            try {
                if (active_sr_ != 0 && (!core_ || !core_->bypass())) {
                    flushToOutput();
                    resetState();
                }
                if (active_sr_ != sr || active_ch_ != ch || active_ch_cfg_ != ch_cfg) {
                    initStreams(sr, ch, ch_cfg);
                }
            } catch (const exception_aborted&) {
                resetState();
                throw;
            } catch (const std::exception& e) {
                console::printf("Neoium PEQ: bypass init error: %s", e.what());
                resetState();
            } catch (...) {
                console::error("Neoium PEQ: unknown bypass init error");
                resetState();
            }
            return true;
        }

        try {
            p_abort.check();
            if (sr != active_sr_ || ch != active_ch_ || ch_cfg != active_ch_cfg_) {
                if (active_sr_ != 0) flushToOutput();
                initStreams(sr, ch, ch_cfg);
            }

            // Process incoming chunk in bounded slices so huge upstream chunks never spike memory
            // and emitted downstream chunks stay strictly within <= kMaxEmitFrames.
            bool have_last = false;
            size_t last_frames = 0;

            for (size_t off = 0; off < frames; off += kProcessSliceFrames) {
                p_abort.check();
                const size_t slice = std::min(kProcessSliceFrames, frames - off);
                for (unsigned c = 0; c < ch; ++c) {
                    in_ch_[c].resize(slice);
                    out_ch_[c].clear();
                }
                for (size_t i = 0; i < slice; ++i) {
                    const audio_sample* row = src + (off + i) * ch;
                    for (unsigned c = 0; c < ch; ++c) {
                        const double v = row[c];
                        in_ch_[c][i] = (std::isfinite(v) && std::fabs(v) < 1e100) ? v : 0.0;
                    }
                }
                for (unsigned c = 0; c < ch; ++c) {
                    streams_[c].push(in_ch_[c].data(), slice, out_ch_[c]);
                }

                const size_t out_frames = out_ch_[0].size();
                if (out_frames == 0) continue;

                if (have_last) {
                    audio_chunk* c = insert_chunk(last_frames * ch);
                    if (c) c->set_data(last_interleaved_.data(), last_frames, ch, sr, ch_cfg);
                    have_last = false;
                }

                for (size_t o = 0; o < out_frames; o += kMaxEmitFrames) {
                    const size_t emit_n = std::min(kMaxEmitFrames, out_frames - o);
                    const bool is_tail = (o + emit_n == out_frames);
                    auto& dst = is_tail ? last_interleaved_ : interleaved_;
                    dst.resize(emit_n * ch);
                    for (size_t i = 0; i < emit_n; ++i) {
                        audio_sample* row = dst.data() + i * ch;
                        for (unsigned c = 0; c < ch; ++c) row[c] = out_ch_[c][o + i];
                    }
                    if (is_tail) {
                        have_last = true;
                        last_frames = emit_n;
                    } else {
                        audio_chunk* c = insert_chunk(emit_n * ch);
                        if (c) c->set_data(dst.data(), emit_n, ch, sr, ch_cfg);
                    }
                }
            }

            if (!have_last) return false;
            chunk->set_data(last_interleaved_.data(), last_frames, ch, sr, ch_cfg);
            return true;
        } catch (const exception_aborted&) {
            resetState();
            throw;
        } catch (const std::exception& e) {
            console::printf("Neoium PEQ: error: %s", e.what());
            resetState();
            return false;
        } catch (...) {
            console::error("Neoium PEQ: unknown error");
            resetState();
            return false;
        }
    }

    void on_endofplayback(abort_callback&) override {
        if (active_sr_ != 0) {
            try { flushToOutput(); } catch (...) {}
            resetState();
        }
    }

    void on_endoftrack(abort_callback&) override {
        // Keep streaming seamlessly across same-SR gapless tracks.
    }

    void flush() override {
        resetState();
    }

    double get_latency() override {
        if (active_sr_ == 0 || streams_.empty()) return 0.0;
        return static_cast<double>(streams_[0].bufferedSamples()) / static_cast<double>(active_sr_);
    }

    bool need_track_change_mark() override {
        return false;
    }

private:
    void initStreams(unsigned sr, unsigned ch, unsigned ch_cfg) {
        if (!core_ || core_sr_ != sr) {
            core_ = std::make_shared<const fb2k_peq64::MinPhaseEqCore>(static_cast<double>(sr), cfg_);
            core_sr_ = sr;
            streams_.clear();
        }
        if (streams_.size() != ch) {
            streams_.clear();
            streams_.reserve(ch);
            for (unsigned c = 0; c < ch; ++c) streams_.emplace_back(core_);
            in_ch_.assign(ch, {});
            out_ch_.assign(ch, {});
        } else {
            for (auto& s : streams_) s.reset();
        }
        active_sr_ = sr;
        active_ch_ = ch;
        active_ch_cfg_ = ch_cfg;
    }

    void flushToOutput() {
        if (streams_.empty() || !core_) return;
        if (streams_[0].bufferedSamples() == 0) {
            for (auto& s : streams_) s.reset();
            return;
        }
        for (unsigned c = 0; c < active_ch_; ++c) {
            out_ch_[c].clear();
            streams_[c].flush(out_ch_[c]);
        }
        const size_t out_frames = out_ch_[0].size();
        for (size_t o = 0; o < out_frames; o += kMaxEmitFrames) {
            const size_t emit_n = std::min(kMaxEmitFrames, out_frames - o);
            interleaved_.resize(emit_n * active_ch_);
            for (size_t i = 0; i < emit_n; ++i) {
                audio_sample* row = interleaved_.data() + i * active_ch_;
                for (unsigned c = 0; c < active_ch_; ++c) row[c] = out_ch_[c][o + i];
            }
            audio_chunk* c = insert_chunk(emit_n * active_ch_);
            if (c) c->set_data(interleaved_.data(), emit_n, active_ch_, active_sr_, active_ch_cfg_);
        }
    }

    void resetState() {
        for (auto& s : streams_) s.reset();
        for (auto& v : in_ch_) v.clear();
        for (auto& v : out_ch_) v.clear();
        interleaved_.clear();
        last_interleaved_.clear();
        active_sr_ = 0;
        active_ch_ = 0;
        active_ch_cfg_ = 0;
    }

    EqConfig cfg_;
    unsigned core_sr_ = 0;
    unsigned active_sr_ = 0;
    unsigned active_ch_ = 0;
    unsigned active_ch_cfg_ = 0;
    std::shared_ptr<const fb2k_peq64::MinPhaseEqCore> core_;
    std::vector<fb2k_peq64::StreamingEq> streams_;
    std::vector<std::vector<double>> in_ch_;
    std::vector<std::vector<double>> out_ch_;
    std::vector<audio_sample> interleaved_;
    std::vector<audio_sample> last_interleaved_;
};

#ifndef FB2K_DSP_UNIT_TEST
static dsp_factory_t<dsp_peq64> g_dsp_peq64_factory;
#endif

}  // namespace

#ifdef FB2K_DSP_UNIT_TEST
GUID fb2k_test_peq64_guid() { return kDspGuid; }
void fb2k_test_make_peq64_preset(const fb2k_peq64::EqConfig& cfg, dsp_preset& out) { makePreset(cfg, out); }
service_ptr_t<dsp_v3> fb2k_test_create_peq64(const dsp_preset& in) {
    return new service_impl_t<dsp_peq64>(in);
}
#endif
