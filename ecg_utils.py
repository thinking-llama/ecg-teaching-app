"""ECG waveform generation utilities — Gaussian-based synthetic ECG."""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

FS = 500  # samples/second


# ── Low-level helpers ────────────────────────────────────────────────────────

def _g(t, mu, sigma, amp):
    """Single Gaussian bump."""
    return amp * np.exp(-0.5 * ((t - mu) / max(sigma, 1e-6)) ** 2)


def _ramp(t, t0, t1, amp0, amp1):
    """Linear ramp from amp0 to amp1 between t0 and t1, zero elsewhere."""
    out = np.zeros_like(t)
    mask = (t >= t0) & (t <= t1)
    if mask.sum() > 0:
        out[mask] = np.linspace(amp0, amp1, mask.sum())
    return out


# ── Single-beat generator ────────────────────────────────────────────────────

def make_beat(
    rr=0.80,
    pr=0.16,
    qrs_dur=0.08,
    # Wave amplitudes (mV)
    p_amp=0.15,
    r_amp=1.00,
    q_amp=-0.04,
    s_amp=-0.15,
    t_amp=0.30,
    u_amp=0.00,
    # Modifications
    st=0.00,           # ST elevation (+) or depression (-)
    t_invert=False,
    # P-wave morphology
    no_p=False,
    biphasic_p=False,  # Left atrial enlargement
    tall_p=False,      # Right atrial enlargement (P pulmonale)
    pr_depression=False,
    # QRS morphology
    lbbb=False,
    rbbb=False,
    pvc=False,         # Broad bizarre QRS (PVC/VT morphology)
    wide_qrs=False,    # Generic wide QRS
    delta=False,       # WPW delta wave
    notch_qrs=False,   # Notched R (LBBB variant)
    # T-wave morphology
    peaked_t=False,    # Hyperkalemia
    flat_t=False,
    # Special patterns
    osborn=False,      # J / Osborn wave (hypothermia)
    brugada=False,     # Brugada type-1 coved pattern
    epsilon=False,     # Epsilon wave (RV dysplasia)
    sine_wave=False,   # Severe hyperkalemia — flat sine
    retrograde_p=False,
):
    """Return (t_arr, y_arr) for a single beat of duration `rr` seconds."""
    n = max(int(rr * FS), 2)
    t = np.linspace(0, rr, n)
    y = np.zeros(n)

    if sine_wave:
        y = r_amp * 0.7 * np.sin(2 * np.pi * 2.2 * t)
        return t, y

    # ── P wave ──────────────────────────────────────────────────────────────
    pc = 0.09  # P-wave center
    if not no_p:
        if retrograde_p:
            # Inverted P just before QRS
            y += _g(t, pr - 0.04, 0.018, -abs(p_amp))
        elif biphasic_p:
            y += _g(t, pc - 0.018, 0.017, p_amp * 1.3)
            y += _g(t, pc + 0.022, 0.019, -p_amp * 0.85)
        elif tall_p:
            y += _g(t, pc, 0.013, p_amp * 2.5)
        else:
            y += _g(t, pc, 0.022, p_amp)

    # PR-segment depression (pericarditis)
    if pr_depression and not no_p:
        pr_mid = pc + 0.04 + (pr - pc - 0.04) / 2
        y += _g(t, pr_mid, (pr - pc - 0.04) / 4, -0.10)

    # ── QRS complex ─────────────────────────────────────────────────────────
    qs = pr  # QRS onset

    if delta:
        # WPW: short PR + slurred upstroke
        qs = max(pr - 0.04, 0.08)
        dd = 0.035
        y += _ramp(t, qs, qs + dd, 0.0, r_amp * 0.35)
        qs += dd * 0.4
        qrs_dur = qrs_dur * 1.35

    w = qrs_dur

    if lbbb:
        # Broad notched (M-shaped) R, no Q, discordant ST-T
        y += _g(t, qs + w * 0.27, w * 0.12, r_amp * 0.55)
        y += _g(t, qs + w * 0.68, w * 0.12, r_amp * 0.82)
        y += _g(t, qs + w * 0.93, w * 0.05, -0.08)
        tc = qs + w + 0.07 + 0.09
        y += _g(t, tc, 0.050, -0.30 - abs(st) * 0.3)
        return t, y

    if rbbb:
        # rSR' in V1, wide S in lateral leads
        y += _g(t, qs + w * 0.16, w * 0.07, r_amp * 0.28)   # r
        y += _g(t, qs + w * 0.46, w * 0.07, -r_amp * 0.52)  # S
        y += _g(t, qs + w * 0.80, w * 0.10, r_amp * 0.90)   # R'
        tc = qs + w + 0.07 + 0.09
        y += _g(t, tc, 0.052, -abs(t_amp) * 0.55 if t_invert else t_amp * 0.45)
        return t, y

    if brugada:
        # Type-1 coved: peaked R', descending ST, inverted T in V1
        y += _g(t, qs + w * 0.15, w * 0.07, r_amp * 0.22)
        y += _g(t, qs + w * 0.44, w * 0.07, -r_amp * 0.38)
        y += _g(t, qs + w * 0.78, w * 0.11, r_amp * 1.10)
        qrs_end = qs + w
        slope_end = qrs_end + 0.14
        y += _ramp(t, qrs_end, slope_end, 0.35, 0.0)
        y += _g(t, qrs_end + 0.18, 0.045, -0.22)
        return t, y

    if pvc:
        # Broad bizarre QRS, discordant T
        pw = max(w, 0.14)
        y += _g(t, qs + pw * 0.33, pw * 0.17, r_amp * 1.40)
        y += _g(t, qs + pw * 0.76, pw * 0.14, -r_amp * 0.95)
        tc = qs + pw + 0.09 + 0.11
        y += _g(t, tc, 0.065, -abs(t_amp) * 0.90)
        return t, y

    if wide_qrs:
        y += _g(t, qs + w * 0.12, w * 0.06, q_amp)
        y += _g(t, qs + w * 0.40, w * 0.18, r_amp)
        y += _g(t, qs + w * 0.76, w * 0.06, s_amp)
    else:
        # Normal morphology
        y += _g(t, qs + w * 0.12, w * 0.055, q_amp)
        y += _g(t, qs + w * 0.38, w * 0.105, r_amp)
        y += _g(t, qs + w * 0.72, w * 0.055, s_amp)

    qrs_end = qs + w

    # ── Osborn (J) wave ─────────────────────────────────────────────────────
    if osborn:
        y += _g(t, qrs_end + 0.025, 0.020, 0.45)

    # ── Epsilon wave (RV dysplasia) ──────────────────────────────────────────
    if epsilon:
        y += _g(t, qrs_end + 0.015, 0.012, 0.07)

    # ── T wave ──────────────────────────────────────────────────────────────
    tc = qrs_end + 0.07 + 0.085
    if peaked_t:
        tsig, tamp = 0.025, t_amp * 2.8
    elif flat_t:
        tsig, tamp = 0.08, t_amp * 0.18
    else:
        tsig, tamp = 0.055, t_amp

    y += _g(t, tc, tsig, -abs(tamp) if t_invert else tamp)

    # ── ST shift ────────────────────────────────────────────────────────────
    if st != 0.0:
        st_mask = (t >= qrs_end) & (t <= tc - tsig * 1.5)
        y[st_mask] += st

    # ── U wave ──────────────────────────────────────────────────────────────
    if u_amp > 0:
        y += _g(t, tc + 0.12, 0.030, u_amp)

    return t, y


# ── Multi-beat strip generator ───────────────────────────────────────────────

def make_strip(
    duration=6.0,
    hr=72,
    rhythm="regular",
    # Wenckebach params
    pr_increment=0.05,
    pr_max=0.38,
    # AFib
    afib_noise=True,
    # Per-beat overrides: list of dicts, one per beat (cycles if shorter)
    per_beat_overrides=None,
    seed=42,
    **bkw,
):
    """
    Generate a multi-beat ECG strip.
    rhythm: 'regular' | 'irregular' | 'afib' | 'flutter' | 'sinus_arrhythmia'
            | 'wenckebach' | 'mobitz2' | 'chb'
    Returns (t_arr, y_arr).
    """
    np.random.seed(seed)
    rr = 60.0 / hr
    N = int(duration * FS)
    y_out = np.zeros(N)
    t_out = np.linspace(0, duration, N)

    # ── Atrial flutter ───────────────────────────────────────────────────────
    if rhythm == "flutter":
        fl_rr = 60.0 / 300
        # Sawtooth flutter waves
        phase = (t_out / fl_rr) % 1.0
        sawt = 0.18 * (1.0 - 2.0 * phase)
        y_out += sawt
        # 3:1 block → ventricular rate ~100
        v_rr = fl_rr * 3
        vkw = dict(bkw, no_p=True)
        for s in np.arange(0.15, duration - v_rr, v_rr):
            tb, yb = make_beat(rr=v_rr, **vkw)
            i = int(s * FS)
            e = min(i + len(yb), N)
            y_out[i:e] += yb[: e - i]
        return t_out, y_out

    # ── Complete heart block (CHB) ────────────────────────────────────────────
    if rhythm == "chb":
        a_rr = rr
        v_hr = 35
        v_rr = 60.0 / v_hr
        # P waves only
        p_kw = dict(r_amp=0, q_amp=0, s_amp=0, t_amp=0, st=0, u_amp=0,
                    p_amp=bkw.get("p_amp", 0.15))
        for s in np.arange(0.10, duration - a_rr, a_rr):
            tb, yp = make_beat(rr=a_rr, **p_kw)
            i = int(s * FS)
            e = min(i + len(yp), N)
            y_out[i:e] += yp[: e - i]
        # Ventricular escape beats (wide, no P)
        vkw2 = dict(bkw, no_p=True, wide_qrs=True,
                    qrs_dur=bkw.get("qrs_dur", 0.14), r_amp=0.75, t_amp=0.20)
        for s in np.arange(0.40, duration - v_rr, v_rr):
            tb, yb = make_beat(rr=v_rr, **vkw2)
            i = int(s * FS)
            e = min(i + len(yb), N)
            y_out[i:e] += yb[: e - i]
        return t_out, y_out

    # ── AFib baseline ────────────────────────────────────────────────────────
    if rhythm == "afib":
        bkw["no_p"] = True
        if afib_noise:
            fibrillation = np.random.randn(N) * 0.06
            kern = np.ones(7) / 7
            fibrillation = np.convolve(fibrillation, kern, mode="same")
            y_out += fibrillation

    # ── Build beat start times ────────────────────────────────────────────────
    pr_list = None

    if rhythm in ("irregular", "afib"):
        starts, tc = [], 0.10
        while tc < duration - rr:
            starts.append(tc)
            tc += rr * np.random.uniform(0.55, 1.55)

    elif rhythm == "sinus_arrhythmia":
        starts, tc = [], 0.10
        amp = rr * 0.25
        i = 0
        while tc < duration - rr:
            starts.append(tc)
            variation = amp * np.sin(2 * np.pi * i / 6)
            tc += rr + variation
            i += 1

    elif rhythm == "wenckebach":
        pr_base = bkw.pop("pr", 0.18)
        starts, pr_list = [], []
        tc, pr_curr = 0.10, pr_base
        while tc < duration - rr:
            starts.append(tc)
            pr_list.append(pr_curr)
            pr_curr += pr_increment
            if pr_curr > pr_max:
                # Dropped beat: P wave without QRS (long pause)
                starts.append(None)
                pr_list.append(None)
                pr_curr = pr_base
                tc += rr * 1.9
                continue
            tc += rr

    elif rhythm == "mobitz2":
        dropped = set(bkw.pop("dropped_beats", {2, 5, 8, 11}))
        starts = []
        idx, tc = 0, 0.10
        while tc < duration - rr * 0.4:
            if idx not in dropped:
                starts.append(tc)
            idx += 1
            tc += rr

    else:
        starts = list(np.arange(0.10, duration - rr * 0.35, rr))

    # ── Generate each beat ────────────────────────────────────────────────────
    for i, s in enumerate(starts):
        if s is None:
            continue
        kw = dict(bkw)
        if per_beat_overrides:
            kw.update(per_beat_overrides[i % len(per_beat_overrides)])
        if pr_list and i < len(pr_list) and pr_list[i] is not None:
            kw["pr"] = pr_list[i]
        tb, yb = make_beat(rr=rr, **kw)
        idx = int(s * FS)
        end = min(idx + len(yb), N)
        y_out[idx:end] += yb[: end - idx]

    return t_out, y_out


# ── Special-case generators ──────────────────────────────────────────────────

def make_torsades(duration=5.0, hr=210, seed=7):
    """Twisting QRS amplitude envelope characteristic of Torsades de Pointes."""
    np.random.seed(seed)
    rr = 60.0 / hr
    N = int(duration * FS)
    y_out = np.zeros(N)
    t_out = np.linspace(0, duration, N)

    twist_period = 14  # beats per full twist
    beat_starts = np.arange(0.05, duration - rr, rr)
    for idx, s in enumerate(beat_starts):
        env = np.sin(np.pi * idx / (twist_period / 2))
        tb, yb = make_beat(
            rr=rr,
            no_p=True,
            r_amp=env * 1.55,
            s_amp=env * -0.35,
            t_amp=env * 0.12,
            qrs_dur=0.11,
            wide_qrs=True,
        )
        i = int(s * FS)
        e = min(i + len(yb), N)
        y_out[i:e] += yb[: e - i]

    y_out += 0.04 * np.sin(2 * np.pi * 0.4 * t_out)
    return t_out, y_out


def make_axis_leads(axis_deg=0, hr=72, duration=4.0):
    """Return (t, lead_I, lead_II, lead_aVF) for hexaxial axis demo."""
    theta = np.radians(axis_deg)
    amp_I = np.cos(theta)
    amp_II = np.cos(np.radians(axis_deg - 60))
    amp_aVF = np.sin(theta)

    def _s(amp):
        return make_strip(duration=duration, hr=hr, r_amp=max(abs(amp), 0.1) * np.sign(amp) if amp != 0 else 0.05,
                          q_amp=-0.04 * abs(amp), s_amp=-0.15 * abs(amp), t_amp=0.30 * abs(amp))

    t, I = _s(amp_I)
    _, II = _s(amp_II)
    _, aVF = _s(amp_aVF)
    return t, I, II, aVF


def make_lvh_strip(sv1=1.8, rv5=2.5, hr=68, duration=5.0):
    """LVH: tall R in V5, deep S in V1, lateral strain (ST dep + T inv)."""
    t, v5 = make_strip(duration, hr=hr, r_amp=rv5, s_amp=-0.3,
                       q_amp=-0.06, t_amp=0.30)
    _, v1 = make_strip(duration, hr=hr, r_amp=0.25, s_amp=-sv1,
                       q_amp=-0.02, t_amp=0.15)
    _, lat = make_strip(duration, hr=hr, r_amp=rv5 * 0.8, s_amp=-0.2,
                        st=-0.12, t_invert=True, t_amp=0.25)
    return t, v1, v5, lat


def make_ischemia_strip(territory="inferior", ischemia_type="stemi", hr=80, duration=5.0):
    """ST-elevation or depression/T-inversion per territory."""
    if ischemia_type == "stemi":
        t, aff = make_strip(duration, hr=hr, st=0.35, q_amp=-0.35,
                            t_amp=0.45, r_amp=0.6)
        _, recip = make_strip(duration, hr=hr, st=-0.20, t_amp=0.20)
    else:  # nstemi / ischemia
        t, aff = make_strip(duration, hr=hr, st=-0.18, t_invert=True, t_amp=0.25)
        recip = None
    return t, aff, recip


# ── Matplotlib rendering ─────────────────────────────────────────────────────

def plot_strip(
    t,
    y,
    title="",
    annotations=None,
    figsize=(12, 2.8),
    ylim=None,
    color="black",
    lw=1.5,
):
    """Plot ECG strip on standard pink-grid paper. Returns Matplotlib Figure."""
    fig, ax = plt.subplots(figsize=figsize, facecolor="white")
    ax.set_facecolor("#fff8f0")

    ax.xaxis.set_major_locator(ticker.MultipleLocator(0.2))
    ax.xaxis.set_minor_locator(ticker.MultipleLocator(0.04))
    ax.yaxis.set_major_locator(ticker.MultipleLocator(0.5))
    ax.yaxis.set_minor_locator(ticker.MultipleLocator(0.1))
    ax.grid(True, "major", color="#e07070", lw=0.70, alpha=0.60)
    ax.grid(True, "minor", color="#f0b0b0", lw=0.25, alpha=0.45)

    ax.plot(t, y, color=color, lw=lw)
    ax.set_xlim(0, t[-1])

    if ylim:
        ax.set_ylim(*ylim)
    else:
        pad = max(0.35, (y.max() - y.min()) * 0.25)
        ax.set_ylim(y.min() - pad, y.max() + pad)

    ax.set_xlabel("Time (s)", fontsize=9)
    ax.set_ylabel("mV", fontsize=9)
    if title:
        ax.set_title(title, fontsize=11, fontweight="bold", pad=5)

    if annotations:
        for a in annotations:
            ax.annotate(
                a["text"],
                xy=a["xy"],
                xytext=a["xytext"],
                fontsize=8,
                color="#1a3a6e",
                fontweight="bold",
                ha="center",
                arrowprops=dict(arrowstyle="->", color="#1a3a6e", lw=1.1),
            )

    plt.tight_layout()
    return fig


def plot_multi_lead(strips, title="", figsize=(14, 10)):
    """
    Plot multiple ECG leads.
    strips: list of (label, t, y) tuples.
    """
    n = len(strips)
    cols = 2 if n <= 6 else 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=figsize, facecolor="white")
    axes = np.array(axes).flatten()

    for idx, (label, t, y) in enumerate(strips):
        ax = axes[idx]
        ax.set_facecolor("#fff8f0")
        ax.xaxis.set_major_locator(ticker.MultipleLocator(0.2))
        ax.xaxis.set_minor_locator(ticker.MultipleLocator(0.04))
        ax.yaxis.set_major_locator(ticker.MultipleLocator(0.5))
        ax.yaxis.set_minor_locator(ticker.MultipleLocator(0.1))
        ax.grid(True, "major", color="#e07070", lw=0.5, alpha=0.55)
        ax.grid(True, "minor", color="#f0b0b0", lw=0.20, alpha=0.40)
        ax.plot(t, y, "k-", lw=1.2)
        ax.set_title(label, fontsize=9, fontweight="bold", pad=3)
        ax.set_xlim(0, t[-1])
        pad = max(0.3, (y.max() - y.min()) * 0.25)
        ax.set_ylim(y.min() - pad, y.max() + pad)
        ax.tick_params(labelsize=7)

    for j in range(idx + 1, len(axes)):
        axes[j].set_visible(False)

    if title:
        fig.suptitle(title, fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    return fig
