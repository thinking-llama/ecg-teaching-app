"""ECG Teaching App — Streamlit web application."""

import json
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from streamlit_javascript import st_javascript
from ecg_utils import make_strip, make_torsades, plot_strip, plot_multi_lead, make_lvh_strip

_STORAGE_KEY = "ecg_app_v1"

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ECG Teaching App",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
  [data-testid="stSidebar"] { background: #1a1f2e; }
  [data-testid="stSidebar"] * { color: #e8eaf0 !important; }
  [data-testid="stSidebar"] .stButton button {
      background: transparent; border: none; text-align: left;
      padding: 4px 8px; font-size: 0.88rem; width: 100%;
  }
  [data-testid="stSidebar"] .stButton button:hover { background: #2e3550; }
  .feature-box {
      background: #eaf4fb; border-left: 4px solid #2980b9;
      padding: 12px 16px; border-radius: 4px; margin: 8px 0;
  }
  .pearl-box {
      background: #fdfce4; border-left: 4px solid #f39c12;
      padding: 12px 16px; border-radius: 4px; margin: 8px 0;
  }
  .criteria-box {
      background: #f0faf0; border-left: 4px solid #27ae60;
      padding: 12px 16px; border-radius: 4px; margin: 8px 0;
  }
  .quiz-correct { background: #e8f8e8; padding: 10px; border-radius: 6px; }
  .quiz-wrong   { background: #fde8e8; padding: 10px; border-radius: 6px; }
  h1 { color: #1a3a6e; }
  h2 { color: #2471a3; }
  h3 { color: #1f618d; }
</style>
""", unsafe_allow_html=True)


# ── Curriculum ────────────────────────────────────────────────────────────────
# Each topic: id, title, section, description, features, pearls, ecg_fn, quiz

CURRICULUM = [
    # ════════════════════════════════════════════════════════════════════════
    # SECTION 1 — ECG BASIC CONCEPTS
    # ════════════════════════════════════════════════════════════════════════
    {
        "section": "📐 ECG Basic Concepts",
        "topics": [
            {
                "id": "normal_tracing",
                "title": "Normal Tracing",
                "description": """
A **normal ECG** reflects organised electrical conduction through the heart in sequence:
SA node → atria → AV node → His bundle → bundle branches → Purkinje fibres → ventricles.
Each beat produces a characteristic P-QRS-T waveform on a standard speed of **25 mm/s** and
calibration of **10 mm/mV** (one large box = 0.2 s / 0.5 mV; one small box = 0.04 s / 0.1 mV).
""",
                "features": [
                    "Rate: 60–100 bpm",
                    "Rhythm: regular (RR intervals vary < 10%)",
                    "P wave: upright in leads I, II, aVF; inverted in aVR",
                    "PR interval: 0.12–0.20 s (3–5 small boxes)",
                    "QRS duration: < 0.12 s (< 3 small boxes)",
                    "QTc: ≤ 0.44 s (men), ≤ 0.46 s (women)",
                    "ST segment: isoelectric (< 1 mm deviation)",
                    "T wave: upright in I, II, V4–V6; inverted in aVR normal",
                ],
                "pearls": [
                    "Always check rate, rhythm, axis, intervals, and morphology **in that order**.",
                    "A normal ECG does not exclude serious disease (e.g., PE, early MI).",
                    "Lead aVR is the only lead where a normally inverted P and T is expected.",
                ],
                "ecg_fn": lambda hr=72: make_strip(6.0, hr=hr),
                "sliders": [{"label": "Heart Rate (bpm)", "key": "hr", "min": 40, "max": 150, "default": 72, "step": 5}],
                "quiz": [
                    {
                        "q": "What does the PR interval represent?",
                        "opts": ["Ventricular depolarisation", "AV nodal conduction time", "Atrial repolarisation", "Bundle branch conduction"],
                        "ans": 1,
                        "exp": "The PR interval (0.12–0.20 s) measures conduction from the start of atrial depolarisation (P wave) through the AV node and His-Purkinje system to the start of ventricular depolarisation.",
                    },
                    {
                        "q": "On standard ECG paper at 25 mm/s, one large box equals:",
                        "opts": ["0.04 s", "0.10 s", "0.20 s", "0.40 s"],
                        "ans": 2,
                        "exp": "At 25 mm/s, each large box (5 mm) = 0.20 s and each small box (1 mm) = 0.04 s. One large box = 0.5 mV in the voltage axis.",
                    },
                    {
                        "q": "Which of the following is always upright in a normal ECG?",
                        "opts": ["P wave in aVR", "T wave in V1", "P wave in lead II", "QRS in V1"],
                        "ans": 2,
                        "exp": "The P wave should be upright in lead II (and I, aVF) in normal sinus rhythm because the P wave axis is directed towards the positive electrode of lead II.",
                    },
                ],
            },
            {
                "id": "p_wave",
                "title": "P Wave",
                "description": """
The **P wave** represents **atrial depolarisation**. The right atrium depolarises first (producing the
early part of the P wave), followed by the left atrium. A normal P wave is smooth, rounded, < 0.12 s
wide, and < 0.25 mV (2.5 mm) tall. The P wave axis is normally 0°–75°, producing upright P in I, II
and inverted P in aVR.
""",
                "features": [
                    "Duration: < 0.12 s",
                    "Amplitude: < 0.25 mV (2.5 mm) in limb leads",
                    "Morphology: smooth and rounded",
                    "Upright in I, II, aVF, V4–V6",
                    "Inverted in aVR (normal)",
                    "Biphasic in V1 (normal variant — terminal negative component)",
                ],
                "pearls": [
                    "Absent P waves → AFib, junctional rhythm, or hyperkalemia.",
                    "Notched (bifid) P in II = P mitrale → left atrial enlargement.",
                    "Tall peaked P in II > 2.5 mm = P pulmonale → right atrial enlargement.",
                    "Inverted P before a narrow QRS → retrograde atrial activation (junctional).",
                ],
                "ecg_fn": lambda p_amp=0.15: make_strip(6.0, hr=72, p_amp=p_amp),
                "sliders": [{"label": "P-wave amplitude (mV)", "key": "p_amp", "min": 0.0, "max": 0.40, "default": 0.15, "step": 0.05}],
                "quiz": [
                    {
                        "q": "What is the maximum normal P wave duration?",
                        "opts": ["0.08 s", "0.10 s", "0.12 s", "0.16 s"],
                        "ans": 2,
                        "exp": "A normal P wave is < 0.12 s (3 small boxes). P > 0.12 s suggests left atrial enlargement (P mitrale).",
                    },
                    {
                        "q": "Absent P waves with an irregularly irregular rhythm is most consistent with:",
                        "opts": ["Sinus bradycardia", "Atrial fibrillation", "Complete heart block", "Ventricular tachycardia"],
                        "ans": 1,
                        "exp": "Atrial fibrillation produces absent discrete P waves (replaced by chaotic fibrillatory baseline) and an irregularly irregular ventricular response.",
                    },
                ],
            },
            {
                "id": "pr_interval",
                "title": "PR Interval",
                "description": """
The **PR interval** is measured from the start of the P wave to the start of the QRS complex.
It represents conduction time through the **atria, AV node, and His-Purkinje system**.
Normal: **0.12–0.20 s**. A prolonged PR (> 0.20 s) indicates delayed AV conduction (**1st degree AV block**).
A short PR (< 0.12 s) suggests pre-excitation (WPW, LGL) or an accelerated AV conduction pathway.
""",
                "features": [
                    "Normal: 0.12–0.20 s",
                    "Prolonged (> 0.20 s): 1st degree AV block",
                    "Short (< 0.12 s): pre-excitation (WPW/LGL) or junctional rhythm",
                    "Variable PR: 2nd degree AV block (Mobitz I) or wandering pacemaker",
                ],
                "pearls": [
                    "A long PR alone (1st degree block) is often benign but can progress.",
                    "Short PR + delta wave = WPW; short PR + normal QRS = LGL.",
                    "PR depression (not prolongation) in multiple leads = pericarditis.",
                ],
                "ecg_fn": lambda pr=0.16: make_strip(6.0, hr=65, pr=pr),
                "sliders": [{"label": "PR interval (s)", "key": "pr", "min": 0.08, "max": 0.40, "default": 0.16, "step": 0.02}],
                "quiz": [
                    {
                        "q": "A PR interval of 0.24 s with a P wave before every QRS is:",
                        "opts": ["Normal", "1st degree AV block", "2nd degree AV block", "3rd degree AV block"],
                        "ans": 1,
                        "exp": "A PR interval > 0.20 s with each P wave followed by a QRS is 1st degree AV block — delayed but complete AV conduction.",
                    },
                    {
                        "q": "Short PR interval (< 0.12 s) with a slurred QRS upstroke is characteristic of:",
                        "opts": ["Lown-Ganong-Levine syndrome", "Wolff-Parkinson-White syndrome", "Accelerated junctional rhythm", "Atrial flutter"],
                        "ans": 1,
                        "exp": "WPW features a short PR, delta wave (slurred QRS upstroke from early ventricular pre-excitation via the accessory pathway), and widened QRS.",
                    },
                ],
            },
            {
                "id": "qrs_complex",
                "title": "QRS Complex",
                "description": """
The **QRS complex** represents **ventricular depolarisation**. Normal duration is < 0.12 s.
The Q wave is the first negative deflection; R is the first positive deflection; S is a negative deflection
following R. Not all components need be present. R-wave progression in the precordial leads
(V1 → V6: rS to qR pattern) reflects the normal septal and ventricular activation sequence.
""",
                "features": [
                    "Duration: < 0.12 s (< 3 small boxes)",
                    "Normal septal Q waves: narrow (< 0.04 s) and shallow (< 25% of R) in I, aVL, V5, V6",
                    "R-wave progression: small in V1, increases to dominant in V5–V6",
                    "Amplitude: varies by lead; R + S in V5 or V6 < 3.5 mV (LVH criterion if exceeded)",
                    "QRS axis: −30° to +90° (normal)",
                ],
                "pearls": [
                    "Wide QRS (≥ 0.12 s) = bundle branch block, WPW, ventricular rhythm, or hyperkalaemia.",
                    "Pathological Q: ≥ 0.04 s wide or ≥ 25% of R height → prior MI.",
                    "Poor R-wave progression (PRWP) in V1–V4 suggests anterior MI or LBBB.",
                    "Dominant R in V1 (R > S): RBBB, RVH, posterior MI, WPW (type A), HOCM, dextrocardia.",
                ],
                "ecg_fn": lambda qrs_dur=0.08, r_amp=1.0: make_strip(6.0, hr=70, qrs_dur=qrs_dur, r_amp=r_amp),
                "sliders": [
                    {"label": "QRS duration (s)", "key": "qrs_dur", "min": 0.06, "max": 0.18, "default": 0.08, "step": 0.01},
                    {"label": "R amplitude (mV)", "key": "r_amp", "min": 0.3, "max": 2.8, "default": 1.0, "step": 0.1},
                ],
                "quiz": [
                    {
                        "q": "A QRS duration of 0.14 s most likely indicates:",
                        "opts": ["Normal variant", "Bundle branch block", "Junctional rhythm", "Sinus tachycardia"],
                        "ans": 1,
                        "exp": "A QRS ≥ 0.12 s is abnormally wide, indicating bundle branch block, WPW, ventricular rhythm, or electrolyte disturbance (e.g., hyperkalaemia).",
                    },
                    {
                        "q": "A pathological Q wave is defined as:",
                        "opts": ["Any Q wave", "Q ≥ 0.04 s or ≥ 25% of R height", "Q ≥ 0.02 s", "Q in aVR"],
                        "ans": 1,
                        "exp": "Pathological Q waves are ≥ 0.04 s wide or ≥ 25% of the height of the following R wave. They indicate prior transmural infarction in the appropriate territory.",
                    },
                ],
            },
            {
                "id": "st_segment",
                "title": "ST Segment",
                "description": """
The **ST segment** connects the end of the QRS (J point) to the start of the T wave.
It represents the plateau phase of the ventricular action potential.
Normally isoelectric (within 1 mm of baseline). Displacement (elevation or depression) is one of the
most clinically important ECG findings.
""",
                "features": [
                    "Normal: isoelectric, < 1 mm elevation or depression",
                    "ST elevation: ≥ 1 mm in limb leads, ≥ 2 mm in precordial leads (in two contiguous leads)",
                    "ST depression: ≥ 0.5–1 mm horizontal or downsloping",
                    "J point: junction of QRS end and ST segment onset",
                ],
                "pearls": [
                    "**STEMI pattern**: convex (coved) ST elevation + reciprocal depression in opposite leads.",
                    "**Pericarditis**: saddle-shaped (concave up) diffuse ST elevation + PR depression.",
                    "**Early repolarisation**: J-point notching, concave ST elevation — benign in young adults.",
                    "**Brugada**: coved ST elevation in V1–V2 with RBBB morphology — risk of VF.",
                    "ST depression: subendocardial ischaemia, digoxin (scooping), LVH strain.",
                ],
                "ecg_fn": lambda st=0.0: make_strip(6.0, hr=75, st=st),
                "sliders": [{"label": "ST displacement (mV)", "key": "st", "min": -0.40, "max": 0.60, "default": 0.0, "step": 0.05}],
                "quiz": [
                    {
                        "q": "Diffuse saddle-shaped (concave up) ST elevation in multiple leads with PR depression is most consistent with:",
                        "opts": ["Anterior STEMI", "Pericarditis", "Brugada syndrome", "LVH strain"],
                        "ans": 1,
                        "exp": "Pericarditis produces diffuse saddle-shaped (concave up) ST elevation in most leads (not following a coronary artery distribution) plus PR depression, which is highly specific for pericarditis.",
                    },
                    {
                        "q": "ST elevation meeting STEMI criteria requires ≥ ___ mm in two contiguous precordial leads:",
                        "opts": ["0.5 mm", "1 mm", "2 mm", "3 mm"],
                        "ans": 2,
                        "exp": "STEMI criteria: ≥ 2 mm ST elevation in two contiguous precordial leads (V1–V6) or ≥ 1 mm in limb leads. Some guidelines use ≥ 2.5 mm in men < 40 years in V2–V3.",
                    },
                ],
            },
            {
                "id": "t_u_wave",
                "title": "T Wave & U Wave",
                "description": """
The **T wave** represents ventricular repolarisation. Normally asymmetric (slow upstroke, rapid downstroke),
upright in I, II, V4–V6. The **U wave** is a small positive deflection after the T wave, best seen in V2–V3.
Its origin is debated (Purkinje repolarisation or papillary muscle). U waves are normally < T amplitude.
""",
                "features": [
                    "T wave: upright in I, II, V4–V6; inverted in aVR (normal)",
                    "T inversion in V1–V3: may be normal in women and children",
                    "T wave amplitude: ≤ 5 mm in limb leads, ≤ 10 mm in precordial leads",
                    "U wave: small positive deflection after T, best in V2–V3",
                    "U wave amplitude: < T wave amplitude (normally)",
                    "Prominent U: > 1 mm or taller than T wave — abnormal",
                ],
                "pearls": [
                    "Deep symmetric T inversion in precordials: Wellens syndrome (LAD critical stenosis) or Takotsubo.",
                    "Peaked narrow symmetric T waves: hyperkalemia.",
                    "Prominent U waves: hypokalemia, bradycardia, phenothiazines.",
                    "T-wave inversions in V1–V4 + RBBB pattern = RV strain (e.g., massive PE).",
                    "Deeply inverted wide T waves in multiple leads: Cerebral T waves (intracranial pathology).",
                ],
                "ecg_fn": lambda t_amp=0.30, u_amp=0.0: make_strip(6.0, hr=65, t_amp=t_amp, u_amp=u_amp),
                "sliders": [
                    {"label": "T amplitude (mV)", "key": "t_amp", "min": -0.50, "max": 0.80, "default": 0.30, "step": 0.05},
                    {"label": "U wave amplitude (mV)", "key": "u_amp", "min": 0.0, "max": 0.40, "default": 0.0, "step": 0.05},
                ],
                "quiz": [
                    {
                        "q": "Prominent U waves (U > T) are most classically associated with:",
                        "opts": ["Hyperkalemia", "Hypokalemia", "Hypercalcemia", "Digoxin toxicity"],
                        "ans": 1,
                        "exp": "Hypokalemia is the classic cause of prominent U waves (U > T wave amplitude), often with ST depression and flattened T waves. Hypomagnesemia can produce similar findings.",
                    },
                    {
                        "q": "Deep symmetric T-wave inversions in V1–V4 in a patient with chest pain and no prior ECG most likely suggest:",
                        "opts": ["Normal variant", "Wellens syndrome (LAD stenosis)", "Digoxin effect", "Pericarditis"],
                        "ans": 1,
                        "exp": "Wellens syndrome (Type B: deep symmetric T inversions in V2–V3; Type A: biphasic T in V2–V3) indicates critical LAD stenosis and carries high risk of anterior MI. These patients should not undergo stress testing.",
                    },
                ],
            },
            {
                "id": "qt_interval",
                "title": "QT Interval",
                "description": """
The **QT interval** is measured from the start of the QRS to the end of the T wave.
It represents total ventricular electrical activity (depolarisation + repolarisation).
Because QT shortens with faster heart rates, the **corrected QT (QTc)** uses Bazett's formula:
**QTc = QT / √RR** (RR in seconds). Normal QTc: **≤ 440 ms in men, ≤ 460 ms in women**.
Prolonged QTc predisposes to **Torsades de Pointes** (a polymorphic VT).
""",
                "features": [
                    "QTc: ≤ 440 ms (men), ≤ 460 ms (women) — Bazett's formula",
                    "Prolonged QTc > 500 ms: high risk of Torsades de Pointes",
                    "Shortened QTc < 350 ms: Short QT syndrome (risk of VF)",
                    "QT is best measured in leads II or V5 where T wave is well defined",
                ],
                "pearls": [
                    "Causes of prolonged QTc: congenital (LQTS 1–3), drugs (antiarrhythmics, antipsychotics, antibiotics), electrolytes (↓K, ↓Mg, ↓Ca), hypothyroidism, bradycardia.",
                    "Rule of thumb: at HR 60, QT > 0.44 s is prolonged; at HR 100, QT > 0.36 s is prolonged.",
                    "Bazett's formula overcorrects at high heart rates — Fridericia (cube root) is more accurate.",
                    "Short QT: hypercalcemia, digoxin, hyperthermia, Short QT Syndrome.",
                ],
                "ecg_fn": lambda qt=0.40: make_strip(6.0, hr=65, qrs_dur=0.08, p_amp=0.15, r_amp=1.0,
                                                      t_amp=0.30, u_amp=0.0),
                "sliders": [],  # QTc calculation shown via text, ECG fixed
                "quiz": [
                    {
                        "q": "Using Bazett's formula, if QT = 0.48 s and RR = 0.80 s, QTc is approximately:",
                        "opts": ["380 ms", "430 ms", "537 ms", "600 ms"],
                        "ans": 2,
                        "exp": "QTc = 0.48 / √0.80 = 0.48 / 0.894 ≈ 0.537 s = 537 ms. This is significantly prolonged (normal ≤ 440 ms in men).",
                    },
                    {
                        "q": "A QTc > 500 ms significantly increases risk of:",
                        "opts": ["Atrial fibrillation", "Torsades de Pointes", "Right bundle branch block", "Heart block"],
                        "ans": 1,
                        "exp": "QTc > 500 ms substantially increases the risk of Torsades de Pointes, a polymorphic ventricular tachycardia that can degenerate into ventricular fibrillation.",
                    },
                    {
                        "q": "Hypocalcemia affects the QT interval by:",
                        "opts": ["Shortening it", "Prolonging it via ST lengthening", "Prolonging it via T-wave changes only", "No effect"],
                        "ans": 1,
                        "exp": "Hypocalcemia prolongs the QT interval by lengthening the ST segment (not the T wave itself). This prolongs phase 2 of the action potential. Hypercalcemia shortens QT.",
                    },
                ],
            },
            {
                "id": "axis",
                "title": "Axis Determination",
                "description": """
The **mean electrical axis** (MEA) is the net direction of ventricular depolarisation in the frontal plane,
measured in degrees using the hexaxial reference system.

**Quick method**: find the lead where the QRS is most equiphasic (equally + and −) — the axis is
perpendicular to that lead. Confirm with the direction of the QRS in the lead 90° away.
- **Normal**: −30° to +90°
- **Left axis deviation (LAD)**: −30° to −90°
- **Right axis deviation (RAD)**: +90° to +180°
- **Extreme/northwest axis**: −90° to ±180°
""",
                "features": [
                    "Normal axis: −30° to +90° (upright QRS in I and aVF)",
                    "Left axis deviation (LAD): −30° to −90° (positive I, negative aVF)",
                    "Right axis deviation (RAD): +90° to +180° (negative I, positive aVF)",
                    "Extreme axis: −90° to ±180° (negative I and aVF)",
                ],
                "pearls": [
                    "LAD causes: LAFB (most common), LBBB, inferior MI, WPW (inferior pathway), RV pacing.",
                    "RAD causes: LPFB, RVH, PE, lateral MI, WPW (lateral pathway), dextrocardia.",
                    "In children, RAD is normal.",
                    "Limb lead reversal (LA-RA swap) mimics dextrocardia with negative P and QRS in I.",
                ],
                "ecg_fn": lambda: make_strip(5.0, hr=70),
                "sliders": [],
                "quiz": [
                    {
                        "q": "Lead I shows a predominantly positive QRS and lead aVF shows a predominantly negative QRS. The axis is:",
                        "opts": ["Normal", "Left axis deviation", "Right axis deviation", "Extreme axis"],
                        "ans": 1,
                        "exp": "Positive QRS in lead I (leftward) and negative QRS in lead aVF (upward) places the axis between −30° and −90° = Left Axis Deviation.",
                    },
                    {
                        "q": "Left Axis Deviation (−45° to −90°) is most commonly caused by:",
                        "opts": ["Right ventricular hypertrophy", "Left anterior fascicular block", "Pulmonary embolism", "Hyperkalemia"],
                        "ans": 1,
                        "exp": "Left Anterior Fascicular Block (LAFB) is the most common cause of marked LAD. It produces left axis deviation (typically −45° to −75°) due to delayed activation of the anterosuperior left ventricle.",
                    },
                ],
            },
        ],
    },
    # ════════════════════════════════════════════════════════════════════════
    # SECTION 2 — CHAMBER ENLARGEMENT
    # ════════════════════════════════════════════════════════════════════════
    {
        "section": "🫀 Chamber Enlargement",
        "topics": [
            {
                "id": "lvh",
                "title": "Left Ventricular Hypertrophy (LVH)",
                "description": """
**LVH** produces increased QRS voltage due to increased muscle mass. The classic pattern:
tall R waves in lateral leads (I, aVL, V5–V6) and deep S waves in right precordial leads (V1–V2).
The **strain pattern** (secondary ST depression + T inversion in lateral leads) indicates
significant pressure overload.
""",
                "features": [
                    "Sokolow-Lyon: SV1 + RV5 (or V6) ≥ 35 mm (≥ 3.5 mV)",
                    "Cornell: RaVL + SV3 > 28 mm (men) or > 20 mm (women)",
                    "R in aVL > 11 mm (highly specific)",
                    "LV 'strain': downsloping ST depression + asymmetric T inversion in I, aVL, V5–V6",
                    "Left axis deviation common",
                    "Prolonged QRS with poor R-wave progression in some cases",
                ],
                "pearls": [
                    "ECG has only ~50% sensitivity for LVH — echo is more sensitive.",
                    "Strain pattern suggests significant pressure overload (HTN, AS).",
                    "LVH criteria are less reliable in young athletes (physiological LVH).",
                    "Strain ≠ ischaemia: strain ST changes are asymmetric, follow QRS direction.",
                ],
                "ecg_fn": lambda: make_strip(5.0, hr=68, r_amp=2.6, s_amp=-0.35, t_amp=0.25),
                "sliders": [],
                "quiz": [
                    {
                        "q": "Sokolow-Lyon criterion for LVH is met when SV1 + RV5 exceeds:",
                        "opts": ["25 mm", "30 mm", "35 mm", "40 mm"],
                        "ans": 2,
                        "exp": "The Sokolow-Lyon voltage criterion for LVH: S wave in V1 + R wave in V5 or V6 ≥ 35 mm. This reflects increased LV muscle mass producing larger ECG voltages.",
                    },
                    {
                        "q": "The LV 'strain' pattern (ST depression + T inversion in V5–V6) in LVH indicates:",
                        "opts": ["Acute MI", "Significant pressure overload", "Pericarditis", "Normal variant"],
                        "ans": 1,
                        "exp": "The strain pattern (asymmetric ST depression with T inversion in lateral leads) indicates significant pressure overload from conditions like hypertension or aortic stenosis. It is not a primary ischaemic change.",
                    },
                ],
            },
            {
                "id": "rvh",
                "title": "Right Ventricular Hypertrophy (RVH)",
                "description": """
**RVH** shifts the cardiac axis rightward and alters the normal balance of forces favouring the left
ventricle. Key findings are right axis deviation and a dominant R wave in V1 (normally the right
ventricle is electrically overwhelmed by the larger LV).
""",
                "features": [
                    "Dominant R wave in V1 (R > S in V1, or R ≥ 7 mm)",
                    "Right axis deviation (+90° to +180°)",
                    "Deep S waves in V5–V6 (S > R)",
                    "ST depression + T inversion in V1–V3 (RV strain)",
                    "P pulmonale (tall peaked P > 2.5 mm in II) — suggests right atrial enlargement too",
                    "Clockwise rotation (delayed R-wave progression)",
                ],
                "pearls": [
                    "Causes: pulmonary hypertension, cor pulmonale, pulmonary stenosis, tetralogy of Fallot.",
                    "Differential for dominant R in V1: RBBB, posterior MI, WPW (type A), dextrocardia.",
                    "RVH strain (V1–V3 T inversion) can mimic anterior ischaemia.",
                    "Acute RV strain (massive PE): S1Q3T3 + sinus tachycardia + RBBB.",
                ],
                "ecg_fn": lambda: make_strip(5.0, hr=75, r_amp=1.6, s_amp=-0.5,
                                              t_invert=True, t_amp=0.25),
                "sliders": [],
                "quiz": [
                    {
                        "q": "In RVH, the QRS axis is typically:",
                        "opts": ["Normal (0° to +90°)", "Left axis (−30° to −90°)", "Right axis (+90° to +180°)", "Extreme (−90° to ±180°)"],
                        "ans": 2,
                        "exp": "RVH shifts the mean QRS axis rightward due to increased RV muscle mass overwhelming the normal LV dominance. Right axis deviation (+90° to +180°) is a key ECG feature.",
                    },
                ],
            },
            {
                "id": "lae",
                "title": "Left Atrial Enlargement (LAE)",
                "description": """
**LAE** (also called left atrial abnormality) prolongs atrial depolarisation, widening and often notching
the P wave. In lead V1, the terminal negative component of the P wave (reflecting late left atrial
activation) becomes prominent.
""",
                "features": [
                    "P duration ≥ 0.12 s in lead II (bifid/notched P = P mitrale)",
                    "Inter-peak interval of bifid P ≥ 0.04 s in II",
                    "Negative terminal P wave in V1 > 1 mm deep and 1 mm wide (1 small box²)",
                    "P-wave axis may shift leftward",
                ],
                "pearls": [
                    "Classic cause: mitral stenosis (P mitrale).",
                    "Also seen with: mitral regurgitation, hypertension, heart failure, dilated cardiomyopathy.",
                    "LAE is a risk factor for atrial fibrillation.",
                    "The bifid P in II reflects delayed, asynchronous left atrial depolarisation.",
                ],
                "ecg_fn": lambda: make_strip(5.0, hr=70, biphasic_p=True, p_amp=0.20),
                "sliders": [],
                "quiz": [
                    {
                        "q": "The 'P mitrale' pattern in lead II is characterised by:",
                        "opts": ["Tall peaked P > 2.5 mm", "Broad notched P ≥ 0.12 s with dual peaks", "Absent P waves", "Short PR interval"],
                        "ans": 1,
                        "exp": "P mitrale (classic for LAE) is a broad (≥ 0.12 s), notched P wave in lead II with two peaks (inter-peak interval ≥ 0.04 s). It reflects delayed, asynchronous left atrial depolarisation.",
                    },
                ],
            },
            {
                "id": "rae",
                "title": "Right Atrial Enlargement (RAE)",
                "description": """
**RAE** increases the amplitude of early atrial depolarisation (right atrium activates first),
producing tall, peaked P waves. Because the right atrium depolarises more completely before the left
atrium starts, P duration is usually not prolonged.
""",
                "features": [
                    "Tall peaked P wave > 2.5 mm in lead II (P pulmonale)",
                    "Peaked P in V1 ≥ 1.5 mm",
                    "P-wave duration usually normal (< 0.12 s)",
                    "Rightward P-wave axis",
                ],
                "pearls": [
                    "Classic cause: pulmonary hypertension, COPD, pulmonary stenosis.",
                    "P pulmonale suggests elevated right atrial pressure.",
                    "Often seen alongside RVH signs (RAD, dominant R in V1).",
                    "RAE does not necessarily mean the atrium is enlarged on echo — can be from pressure.",
                ],
                "ecg_fn": lambda: make_strip(5.0, hr=75, tall_p=True, p_amp=0.15),
                "sliders": [],
                "quiz": [
                    {
                        "q": "A peaked P wave > 2.5 mm in lead II is called:",
                        "opts": ["P mitrale", "P pulmonale", "Delta wave", "Epsilon wave"],
                        "ans": 1,
                        "exp": "P pulmonale (tall peaked P > 2.5 mm in lead II) reflects RAE or increased right atrial pressure, classically from chronic pulmonary disease or pulmonary hypertension.",
                    },
                ],
            },
        ],
    },
    # ════════════════════════════════════════════════════════════════════════
    # SECTION 3 — BUNDLE BRANCH BLOCKS
    # ════════════════════════════════════════════════════════════════════════
    {
        "section": "⚡ Bundle Branch Blocks & Hemiblocks",
        "topics": [
            {
                "id": "lbbb",
                "title": "Left Bundle Branch Block (LBBB)",
                "description": """
In **LBBB**, the left bundle fails to conduct, forcing ventricular depolarisation to travel slowly
through myocardium rather than the fast Purkinje system. This **widens the QRS ≥ 0.12 s**,
eliminates the normal septal Q wave, and creates a broad notched R in lateral leads.
**Secondary** ST-T changes are expected (discordant: opposite direction to the main QRS deflection).
""",
                "features": [
                    "QRS duration ≥ 0.12 s (complete) or 0.10–0.12 s (incomplete)",
                    "Broad notched or M-shaped R in I, aVL, V5–V6 (no Q)",
                    "QS or rS pattern in V1 (no R')",
                    "No septal Q waves in lateral leads (I, V5–V6) — Q is absent",
                    "Discordant ST/T: ST depression + T inversion opposite to main QRS direction",
                    "Left axis deviation common",
                ],
                "pearls": [
                    "New LBBB in chest pain = treat as STEMI equivalent until proved otherwise.",
                    "Sgarbossa criteria identify STEMI in LBBB: concordant ST elevation ≥ 1 mm, ST depression ≥ 1 mm in V1–V3, concordant ST elevation ≥ 5 mm (less specific).",
                    "LBBB renders axis, LVH voltage, and ischaemia assessment unreliable.",
                    "Causes: HTN, ischaemic heart disease, cardiomyopathy, aortic valve disease, age-related fibrosis.",
                ],
                "ecg_fn": lambda: make_strip(6.0, hr=70, lbbb=True, qrs_dur=0.14),
                "sliders": [],
                "quiz": [
                    {
                        "q": "Which finding EXCLUDES a diagnosis of LBBB?",
                        "opts": ["QRS ≥ 0.12 s", "Septal Q wave in lead V6", "Broad R in V5", "ST changes discordant to QRS"],
                        "ans": 1,
                        "exp": "LBBB abolishes normal septal Q waves in lateral leads (I, aVL, V5–V6). A septal Q wave in V6 rules out LBBB because septal depolarisation must be intact (left-to-right) for Q to form.",
                    },
                    {
                        "q": "In a patient with LBBB and acute chest pain, ST elevation ≥ 1 mm that is concordant with the QRS direction (Sgarbossa criterion 1) suggests:",
                        "opts": ["Normal LBBB ST change", "Acute MI", "Pericarditis", "LVH strain"],
                        "ans": 1,
                        "exp": "Concordant ST elevation (ST elevation in the same direction as the QRS) in LBBB is abnormal — the normal finding is discordant ST change. Concordant ST elevation ≥ 1 mm strongly suggests acute MI (Sgarbossa criterion 1, score 5).",
                    },
                ],
            },
            {
                "id": "rbbb",
                "title": "Right Bundle Branch Block (RBBB)",
                "description": """
In **RBBB**, the right bundle fails to conduct. The left ventricle depolarises normally (via the left
bundle), but the right ventricle depolarises late via cell-to-cell spread. This produces a **terminal
broad S wave** in I, V5–V6 and the hallmark **rSR' ('rabbit ears')** pattern in V1.
""",
                "features": [
                    "QRS duration ≥ 0.12 s",
                    "rSR' pattern in V1 ('rabbit ears' or M-shape) — R' > initial r",
                    "Broad slurred S wave in I, aVL, V5–V6 (≥ 0.04 s)",
                    "ST depression + T inversion in V1–V2 (secondary, discordant)",
                    "Right axis deviation may be present",
                ],
                "pearls": [
                    "Isolated RBBB can be a normal variant (especially incomplete RBBB).",
                    "New RBBB in the setting of PE: suggests acute RV strain.",
                    "RBBB does NOT prevent interpretation of LVH or ischaemia in lateral leads (unlike LBBB).",
                    "Brugada pattern is RBBB-like in V1 + coved ST elevation.",
                    "Causes: right heart catheterisation, pulmonary embolism, right heart disease, idiopathic.",
                ],
                "ecg_fn": lambda: make_strip(6.0, hr=70, rbbb=True, qrs_dur=0.13),
                "sliders": [],
                "quiz": [
                    {
                        "q": "The hallmark finding in V1 for RBBB is:",
                        "opts": ["QS complex", "Broad monophasic R", "rSR' pattern (M-shape)", "ST elevation"],
                        "ans": 2,
                        "exp": "RBBB produces an rSR' or 'rabbit ears' M-shaped complex in V1, reflecting initial normal septal depolarisation (r), left ventricular depolarisation (S), then delayed right ventricular depolarisation (R').",
                    },
                    {
                        "q": "Broad slurred S waves in leads I and V6 are characteristic of:",
                        "opts": ["LBBB", "RBBB", "LVH", "Anterior MI"],
                        "ans": 1,
                        "exp": "RBBB produces a broad S wave (terminal right ventricular depolarisation vector directed rightward) in leads I, aVL, and V5–V6 — the lateral leads where the terminal force is directed away from the electrode.",
                    },
                ],
            },
            {
                "id": "hemiblocks",
                "title": "Hemiblocks (Fascicular Blocks)",
                "description": """
The left bundle divides into two fascicles: the **anterosuperior** (left anterior) and the
**posteroinferior** (left posterior). Block of each fascicle produces a characteristic axis shift
without significant QRS widening.

**Left Anterior Fascicular Block (LAFB)**: Left axis deviation −45° to −90°. Small q in I/aVL, small r in II/III/aVF.
**Left Posterior Fascicular Block (LPFB)**: Right axis deviation > +90°. Small r in I/aVL, small q in III. (Diagnosis of exclusion — must rule out RVH, PE, lateral MI.)

**Bifascicular block** = RBBB + LAFB or RBBB + LPFB.
**Trifascicular block** = bifascicular + 1st degree AV block (or alternating LBBB/RBBB).
""",
                "features": [
                    "LAFB: LAD −45° to −90°, qR in aVL, rS in II/III/aVF, QRS < 0.12 s",
                    "LPFB: RAD > +90°, rS in I/aVL, qR in III, QRS < 0.12 s (diagnosis of exclusion)",
                    "Both: minimal QRS widening (may add 0.01–0.02 s)",
                    "Bifascicular block (RBBB + LAFB): most common; RBBB + LPFB less common",
                    "Bifascicular + 1st degree AV block = trifascicular block pattern",
                ],
                "pearls": [
                    "LAFB is the most common cause of marked left axis deviation.",
                    "LPFB is rare in isolation — always exclude RVH and lateral MI first.",
                    "Bifascicular block: increased risk of progression to complete heart block, especially if symptomatic.",
                    "New bifascicular block + syncope → consider permanent pacemaker.",
                ],
                "ecg_fn": lambda: make_strip(5.0, hr=70, r_amp=0.8, s_amp=-0.5, q_amp=-0.15),
                "sliders": [],
                "quiz": [
                    {
                        "q": "Left Anterior Fascicular Block (LAFB) produces:",
                        "opts": ["Right axis deviation +110°", "Left axis deviation −60°, qR in aVL", "QRS ≥ 0.12 s with broad R in V5", "P pulmonale"],
                        "ans": 1,
                        "exp": "LAFB produces marked left axis deviation (typically −45° to −90°), with a qR pattern in aVL and rS pattern in the inferior leads. QRS duration is not significantly widened (< 0.12 s).",
                    },
                    {
                        "q": "Which combination constitutes a 'bifascicular block'?",
                        "opts": ["LBBB + 1st degree AV block", "RBBB + Left Anterior Fascicular Block", "LAFB + LPFB", "1st degree + 2nd degree AV block"],
                        "ans": 1,
                        "exp": "Bifascicular block = block of two of the three fascicles. The most common combination is RBBB + LAFB (blocking the right bundle and the left anterior fascicle, leaving only the left posterior fascicle conducting).",
                    },
                ],
            },
        ],
    },
    # ════════════════════════════════════════════════════════════════════════
    # SECTION 4 — ATRIAL RHYTHMS
    # ════════════════════════════════════════════════════════════════════════
    {
        "section": "💓 Atrial Rhythms",
        "topics": [
            {
                "id": "pac",
                "title": "Premature Atrial Contractions (PACs)",
                "description": """
**PACs** occur when an ectopic atrial focus fires before the next expected sinus beat.
The premature P wave (P') has a different morphology from the sinus P (its direction and shape depend
on where the ectopic focus is). The PR interval may be normal, short, or long. PACs are usually followed
by a non-compensatory pause. The QRS is usually narrow (conducted normally).
""",
                "features": [
                    "Early (premature) P' wave with different morphology from sinus P",
                    "PR interval of PAC may differ from sinus PR",
                    "Narrow QRS (usually) — aberrant conduction if QRS wide",
                    "Non-compensatory pause (sinus resets: sum of pre + post = < 2× normal RR)",
                    "Blocked PAC: P' not followed by QRS (P' buried in preceding T wave)",
                ],
                "pearls": [
                    "PACs are common and benign in most people.",
                    "Frequent PACs (bigeminy/trigeminy) can trigger AFib or atrial flutter.",
                    "Blocked PAC mimics AV block — look for a deformed T wave hiding the P'.",
                    "PAC with aberrant conduction (wide QRS) can mimic PVC — key: P' before QRS.",
                ],
                "ecg_fn": lambda: make_strip(7.0, hr=70,
                    per_beat_overrides=[{}, {}, {"p_amp": 0.22, "pr": 0.14, "q_amp": -0.03}, {}, {}, {"p_amp": 0.22, "pr": 0.14, "q_amp": -0.03}, {}]),
                "sliders": [],
                "quiz": [
                    {
                        "q": "A PAC is differentiated from a PVC by:",
                        "opts": ["Wide QRS complex", "Presence of a P' wave before the QRS", "Compensatory pause", "Irregular rhythm"],
                        "ans": 1,
                        "exp": "A PAC has a P' wave before the QRS (ectopic atrial origin), usually narrow QRS, and a non-compensatory pause. A PVC has no preceding P wave, a wide bizarre QRS, and a full compensatory pause.",
                    },
                    {
                        "q": "A PAC not followed by a QRS complex is called:",
                        "opts": ["A blocked PAC", "A PVC", "Complete heart block", "Sinus arrest"],
                        "ans": 0,
                        "exp": "A blocked (non-conducted) PAC occurs when the P' reaches the AV node during its refractory period and fails to conduct. It appears as a deformed T wave (P' buried in T) without a subsequent QRS.",
                    },
                ],
            },
            {
                "id": "atrial_flutter",
                "title": "Atrial Flutter",
                "description": """
**Atrial flutter** is a macro-reentrant atrial tachycardia typically circling the tricuspid valve annulus
(isthmus-dependent flutter) at **~300 bpm**. The AV node limits ventricular conduction, producing 2:1,
3:1, or 4:1 block. The hallmark is a **sawtooth flutter wave** baseline (best in II, III, aVF).
""",
                "features": [
                    "Atrial rate: ~300 bpm (250–350)",
                    "Sawtooth (inverted) flutter waves in II, III, aVF (F waves)",
                    "Flutter waves upright in V1",
                    "Regular ventricular rate at 2:1 (150), 3:1 (100), or 4:1 (75) block",
                    "Narrow QRS (unless aberrant conduction)",
                    "No isoelectric baseline between flutter waves",
                ],
                "pearls": [
                    "2:1 flutter (rate ~150 bpm) can be missed — always look for flutter waves in II, III, aVF.",
                    "Vagal manoeuvre or adenosine will slow ventricular rate transiently, revealing flutter waves.",
                    "Flutter can convert to AFib or sinus rhythm (spontaneously or with cardioversion).",
                    "Ablation of the cavotricuspid isthmus is curative in typical (isthmus-dependent) flutter.",
                ],
                "ecg_fn": lambda: make_strip(6.0, hr=75, rhythm="flutter"),
                "sliders": [],
                "quiz": [
                    {
                        "q": "At what atrial rate does typical atrial flutter occur?",
                        "opts": ["150 bpm", "200 bpm", "300 bpm", "450 bpm"],
                        "ans": 2,
                        "exp": "Typical atrial flutter has an atrial rate of ~300 bpm (range 250–350). The AV node typically conducts at 2:1, producing a ventricular rate of ~150 bpm.",
                    },
                    {
                        "q": "In atrial flutter with 2:1 block, the ventricular rate is approximately:",
                        "opts": ["75 bpm", "100 bpm", "150 bpm", "300 bpm"],
                        "ans": 2,
                        "exp": "With an atrial rate of ~300 bpm and 2:1 block, the ventricles respond to every other flutter wave, producing a ventricular rate of ~150 bpm. A regular tachycardia at exactly 150 should always prompt a search for flutter.",
                    },
                ],
            },
            {
                "id": "afib",
                "title": "Atrial Fibrillation (AFib)",
                "description": """
**Atrial fibrillation** is the most common sustained arrhythmia. It results from chaotic, disorganised
atrial electrical activity (multiple micro-reentrant wavelets), replacing organised P waves with a
fine or coarse **fibrillatory baseline**. AV nodal conduction is irregular, producing the characteristic
**irregularly irregular** ventricular response.
""",
                "features": [
                    "Absent distinct P waves — replaced by fibrillatory (f) baseline",
                    "Irregularly irregular RR intervals (hallmark)",
                    "Narrow QRS (unless aberrant conduction or pre-existing BBB)",
                    "Ventricular rate varies (60–170 bpm in uncontrolled AFib)",
                    "Atrial rate: 350–600 impulses/min (chaotic, not organised)",
                ],
                "pearls": [
                    "CHA₂DS₂-VASc score guides anticoagulation to prevent stroke.",
                    "Rapid AFib (rate > 150) with wide QRS = consider AFib + WPW (dangerous — avoid AV nodal blockers).",
                    "Long-standing AFib can cause tachycardia-induced cardiomyopathy.",
                    "Lone AFib (no structural heart disease, age < 60) has low stroke risk.",
                    "Coarse vs fine fibrillation does not predict cardioversion success reliably.",
                ],
                "ecg_fn": lambda: make_strip(7.0, hr=80, rhythm="afib", afib_noise=True),
                "sliders": [],
                "quiz": [
                    {
                        "q": "The pathognomonic rhythm feature of atrial fibrillation is:",
                        "opts": ["Regular rhythm at 150 bpm", "Sawtooth flutter waves", "Irregularly irregular rhythm with absent P waves", "Wide QRS tachycardia"],
                        "ans": 2,
                        "exp": "AFib is characterised by an irregularly irregular ventricular rhythm and absent discrete P waves (replaced by a chaotic fibrillatory baseline). The 'irregularly irregular' RR interval pattern is the clinical hallmark.",
                    },
                    {
                        "q": "Rapid AFib (rate > 200 bpm) with an irregular wide-complex rhythm should raise concern for:",
                        "opts": ["Ventricular fibrillation", "AFib with WPW (pre-excitation)", "Third-degree heart block", "Torsades de Pointes"],
                        "ans": 1,
                        "exp": "Rapid AFib with wide QRS and irregular rhythm (not monomorphic) in a young patient is AFib with WPW until proved otherwise. The accessory pathway conducts without AV nodal limitation, producing very fast ventricular rates. Avoid AV nodal blockers (adenosine, verapamil, digoxin) — can precipitate VF.",
                    },
                ],
            },
            {
                "id": "mat",
                "title": "Multifocal Atrial Tachycardia (MAT)",
                "description": """
**MAT** results from multiple ectopic atrial foci firing in a rapid, disorganised fashion.
Defining features: rate > 100 bpm, ≥ 3 distinct P wave morphologies in the same lead, irregular RR intervals.
It is strongly associated with **COPD** and pulmonary hypertension. It can be mistaken for AFib
(both are irregular) — the key distinction is the presence of discrete, organised (though varying) P waves.
""",
                "features": [
                    "Heart rate > 100 bpm",
                    "≥ 3 distinct P wave morphologies in a single lead",
                    "Irregular PR intervals and RR intervals",
                    "All P waves conduct (narrow QRS follows each P)",
                    "No dominant pacemaker",
                ],
                "pearls": [
                    "MAT ≠ AFib: MAT has identifiable (variable) P waves; AFib has chaotic baseline.",
                    "MAT is almost always a secondary arrhythmia — treat the underlying cause (COPD, hypoxia, hypomagnesemia, theophylline toxicity).",
                    "Rate control with verapamil or metoprolol; avoid adenosine (ineffective).",
                    "Magnesium replenishment often improves MAT.",
                ],
                "ecg_fn": lambda: make_strip(7.0, hr=105, rhythm="irregular",
                    per_beat_overrides=[
                        {"p_amp": 0.12, "pr": 0.17},
                        {"p_amp": 0.22, "pr": 0.14},
                        {"p_amp": 0.08, "pr": 0.20},
                        {"p_amp": 0.18, "pr": 0.16},
                        {"p_amp": 0.25, "pr": 0.13},
                        {"p_amp": 0.10, "pr": 0.19},
                    ]),
                "sliders": [],
                "quiz": [
                    {
                        "q": "MAT requires at least ___ distinct P wave morphologies:",
                        "opts": ["2", "3", "4", "5"],
                        "ans": 1,
                        "exp": "MAT is defined by ≥ 3 distinct P wave morphologies in a single lead, rate > 100 bpm, and irregular RR intervals. The presence of varied P morphologies distinguishes MAT from AFib.",
                    },
                    {
                        "q": "MAT is most classically associated with which condition?",
                        "opts": ["Hypertension", "COPD / pulmonary disease", "Hypothyroidism", "Aortic stenosis"],
                        "ans": 1,
                        "exp": "MAT is most strongly associated with COPD and pulmonary hypertension, often in the setting of hypoxia. Theophylline toxicity, hypomagnesemia, and sepsis are other common triggers.",
                    },
                ],
            },
        ],
    },
    # ════════════════════════════════════════════════════════════════════════
    # SECTION 5 — AV BLOCK
    # ════════════════════════════════════════════════════════════════════════
    {
        "section": "🔗 AV Block",
        "topics": [
            {
                "id": "av_block_1",
                "title": "First Degree AV Block",
                "description": """
In **first degree AV block**, every P wave conducts to the ventricles but conduction is delayed,
producing a **PR interval > 0.20 s**. The PR interval is constant. This is usually a benign finding
but reflects slowed AV nodal or infranodal conduction.
""",
                "features": [
                    "PR interval > 0.20 s (> 5 small boxes)",
                    "Constant (fixed) PR interval",
                    "Every P wave is followed by a QRS",
                    "Regular rhythm",
                    "Normal QRS unless bundle branch block coexists",
                ],
                "pearls": [
                    "Usually benign; seen in athletes, elderly, inferior MI, myocarditis, drugs (digoxin, beta-blockers, calcium channel blockers).",
                    "PR > 0.30 s: 'marked' first degree block — may cause AV dyssynchrony.",
                    "Does not require treatment in isolation.",
                    "Can progress to higher-degree block; monitor if symptomatic or associated with BBB.",
                ],
                "ecg_fn": lambda pr=0.26: make_strip(6.0, hr=65, pr=pr),
                "sliders": [{"label": "PR interval (s)", "key": "pr", "min": 0.12, "max": 0.44, "default": 0.26, "step": 0.02}],
                "quiz": [
                    {
                        "q": "First degree AV block is defined by PR interval:",
                        "opts": ["> 0.12 s", "> 0.20 s with dropped beats", "> 0.20 s with all beats conducting", "Variable PR"],
                        "ans": 2,
                        "exp": "First degree AV block: PR > 0.20 s (> 200 ms) with every P wave conducting (no dropped beats). Every P is followed by a QRS — only the conduction time is prolonged.",
                    },
                ],
            },
            {
                "id": "av_block_2_mobitz1",
                "title": "Second Degree AV Block — Mobitz I (Wenckebach)",
                "description": """
In **Mobitz I (Wenckebach)**, the PR interval **progressively lengthens** with each beat until a
P wave fails to conduct (QRS dropped). The cycle then resets. This pattern results from gradually
increasing AV nodal refractoriness. The block is typically **at the AV node level** and is often
benign, especially in inferior MI or athletes.
""",
                "features": [
                    "PR interval progressively lengthens beat-to-beat",
                    "RR intervals progressively shorten (increments decrease)",
                    "A P wave occurs without a QRS (blocked beat)",
                    "Group beating pattern (clusters of conducted beats)",
                    "Pause < 2× the shortest RR interval",
                    "Narrow QRS (usually — block is at AV node level)",
                ],
                "pearls": [
                    "Wenckebach is the most common 2nd degree block in inferior MI (right coronary artery supplies the AV node).",
                    "Usually does not require pacing unless symptomatic.",
                    "PR increment decreases with each beat, so RR intervals shorten — this is the classic 'footprint'.",
                    "Mobitz I is usually benign; Mobitz II is more serious and often requires pacing.",
                ],
                "ecg_fn": lambda: make_strip(8.0, hr=65, rhythm="wenckebach",
                                              pr=0.18, pr_increment=0.06, pr_max=0.40),
                "sliders": [],
                "quiz": [
                    {
                        "q": "In Mobitz I (Wenckebach), the PR interval:",
                        "opts": ["Is fixed and then suddenly a beat is dropped", "Progressively lengthens until a beat is dropped", "Is variable with no pattern", "Is always > 0.40 s"],
                        "ans": 1,
                        "exp": "Mobitz I is characterised by progressive PR lengthening until a P wave fails to conduct (QRS dropped), then the cycle resets with a shorter PR. The RR intervals actually shorten as PR increments diminish.",
                    },
                ],
            },
            {
                "id": "av_block_2_mobitz2",
                "title": "Second Degree AV Block — Mobitz II",
                "description": """
In **Mobitz II**, the PR interval is **constant** but periodically a P wave fails to conduct
(no QRS). The block is usually **below the AV node** (His bundle or bundle branches), making
it more dangerous and more likely to progress to complete heart block. Wide QRS is often present.
""",
                "features": [
                    "Constant PR interval in conducted beats",
                    "Sudden dropped QRS without prior PR lengthening",
                    "Often wide QRS (infranodal block)",
                    "2:1, 3:1 patterns possible",
                    "More serious: risk of sudden progression to complete heart block",
                ],
                "pearls": [
                    "Mobitz II requires consideration of permanent pacemaker (high risk of sudden CHB).",
                    "Usually due to infranodal disease (bilateral bundle branch disease).",
                    "Associated with anterior MI (septal branch of LAD supplies the bundle branches).",
                    "Distinguished from Mobitz I by constant PR and absence of PR lengthening.",
                ],
                "ecg_fn": lambda: make_strip(8.0, hr=68, rhythm="mobitz2",
                                              dropped_beats={2, 5, 8, 11}, pr=0.20),
                "sliders": [],
                "quiz": [
                    {
                        "q": "Which feature best distinguishes Mobitz II from Mobitz I?",
                        "opts": ["Dropped beats are present", "PR interval is constant before the dropped beat", "Wide QRS complex", "Slow heart rate"],
                        "ans": 1,
                        "exp": "Mobitz II has a constant PR interval in all conducted beats, with sudden unexpected dropping of a QRS. Mobitz I has progressive PR lengthening. Both have dropped beats.",
                    },
                ],
            },
            {
                "id": "av_block_3",
                "title": "Third Degree (Complete) AV Block",
                "description": """
In **complete heart block (CHB)**, no atrial impulses conduct to the ventricles.
The atria and ventricles beat **independently** (AV dissociation). The ventricles are sustained by
an **escape rhythm**: junctional (narrow QRS, rate 40–60) if block is at AV node, or ventricular
(wide QRS, rate 20–40) if infranodal.
""",
                "features": [
                    "P waves and QRS complexes completely independent (AV dissociation)",
                    "P-wave rate > QRS rate",
                    "Regular PP intervals, regular RR intervals (each at own rate)",
                    "Escape rhythm: junctional (narrow QRS, 40–60 bpm) or ventricular (wide, 20–40 bpm)",
                    "No PR relationship — PR varies constantly",
                ],
                "pearls": [
                    "Ventricular escape rhythm (wide QRS) = infranodal block = more dangerous.",
                    "Causes: inferior MI (usually reversible), anterior MI (irreversible, needs PPM), Lyme disease, congenital, drugs, degenerative.",
                    "Haemodynamic compromise → transcutaneous pacing first, then transvenous PPM.",
                    "Cannon A waves in JVP (atria contracting against closed AV valves).",
                ],
                "ecg_fn": lambda: make_strip(7.0, hr=80, rhythm="chb"),
                "sliders": [],
                "quiz": [
                    {
                        "q": "Complete heart block is characterised by:",
                        "opts": ["Progressive PR lengthening", "Constant PR with occasional dropped beats", "AV dissociation (P and QRS independent)", "Absent P waves"],
                        "ans": 2,
                        "exp": "Complete (third degree) AV block: no atrial impulses conduct to the ventricles. P waves and QRS complexes are completely independent, each at their own rate. The ventricular rate is maintained by a slow escape rhythm.",
                    },
                    {
                        "q": "In complete heart block, a wide QRS escape rhythm at 30–40 bpm suggests:",
                        "opts": ["AV nodal block (junctional escape)", "Infranodal (His or bundle branch) block", "WPW", "Wenckebach"],
                        "ans": 1,
                        "exp": "A wide QRS escape rhythm (< 40 bpm) in CHB indicates the block is infranodal (below the His bundle), with ventricular escape. This is more dangerous and haemodynamically unstable than junctional escape (narrow QRS, 40–60 bpm, nodal block).",
                    },
                ],
            },
        ],
    },
    # ════════════════════════════════════════════════════════════════════════
    # SECTION 6 — AV JUNCTIONAL RHYTHMS
    # ════════════════════════════════════════════════════════════════════════
    {
        "section": "🔄 AV Junctional Rhythms",
        "topics": [
            {
                "id": "junctional_rhythm",
                "title": "Junctional Rhythms",
                "description": """
**Junctional rhythms** arise from the AV junction (AV node / His bundle), firing when the SA node
fails or slows. The ventricular depolarisation is via the normal His-Purkinje system, so the QRS is
**narrow**. P waves may be absent, retrograde (inverted in II, III, aVF), or buried within the QRS.
- **Passive junctional escape**: rate 40–60 bpm (rescue rhythm when SA node fails)
- **Accelerated junctional**: rate 60–100 bpm (non-paroxysmal; digoxin toxicity, inferior MI)
- **Junctional tachycardia**: rate > 100 bpm
""",
                "features": [
                    "Narrow QRS (unless aberrant conduction)",
                    "P waves absent, retrograde (inverted in II/III/aVF), or dissociated",
                    "If retrograde P: may precede QRS (PR < 0.12 s), be within QRS, or follow QRS (short RP)",
                    "Junctional escape: 40–60 bpm",
                    "Accelerated junctional: 60–100 bpm",
                    "Junctional tachycardia: > 100 bpm",
                ],
                "pearls": [
                    "Junctional escape is a safety mechanism — do not suppress it if the SA node is failing.",
                    "Accelerated junctional rhythm in post-MI: usually inferior MI (right coronary).",
                    "Digoxin toxicity: accelerated junctional rhythm is a classic sign.",
                    "Non-paroxysmal junctional tachycardia (< 120 bpm) vs AVNRT (usually 150–250 bpm).",
                ],
                "ecg_fn": lambda: make_strip(6.0, hr=50, no_p=True),
                "sliders": [],
                "quiz": [
                    {
                        "q": "A junctional escape rhythm has a rate of approximately:",
                        "opts": ["20–40 bpm", "40–60 bpm", "60–100 bpm", "100–150 bpm"],
                        "ans": 1,
                        "exp": "The AV junctional pacemaker fires at its intrinsic rate of 40–60 bpm. It acts as an escape mechanism when the SA node rate falls below this. Rates 60–100 are 'accelerated junctional'; > 100 is junctional tachycardia.",
                    },
                    {
                        "q": "Accelerated junctional rhythm is classically associated with:",
                        "opts": ["Sinus node disease", "Digoxin toxicity", "Hyperkalaemia", "Atrial flutter"],
                        "ans": 1,
                        "exp": "Accelerated junctional rhythm (rate 60–100 bpm) is a classic manifestation of digoxin toxicity, where enhanced automaticity in the AV junction overrides the SA node. Also seen in inferior MI.",
                    },
                ],
            },
        ],
    },
    # ════════════════════════════════════════════════════════════════════════
    # SECTION 7 — ISCHAEMIA & INFARCTION
    # ════════════════════════════════════════════════════════════════════════
    {
        "section": "🔴 Ischaemia & Infarction",
        "topics": [
            {
                "id": "stemi",
                "title": "STEMI — ST-Elevation MI",
                "description": """
**STEMI** results from acute total occlusion of a coronary artery, causing transmural ischaemia.
The classic ECG evolution: **hyperacute T waves** → **ST elevation** → **pathological Q waves**
→ **T wave inversion** → **Q waves persist** (scar). Reciprocal ST depression in the opposite leads
is highly specific for STEMI. Localisation guides intervention.

**Territories**:
- Inferior (RCA): II, III, aVF ↑; I, aVL reciprocal depression
- Anterior (LAD): V1–V4 ↑; II, III, aVF reciprocal
- Lateral (LCx): I, aVL, V5–V6 ↑
- Posterior (RCA/LCx): V1–V2 ST depression, tall R in V1
""",
                "features": [
                    "ST elevation ≥ 1 mm in ≥ 2 contiguous limb leads (≥ 2 mm in precordial)",
                    "Reciprocal ST depression in opposite leads (highly specific)",
                    "Hyperacute (tall, peaked) T waves — earliest change",
                    "Pathological Q waves — develop over hours (necrosis marker)",
                    "Territorial distribution follows coronary anatomy",
                ],
                "pearls": [
                    "Call a STEMI if new LBBB + chest pain, or De Winter T waves (V1–V6 upsloping ST depression + peaked T = anterior STEMI equivalent).",
                    "Inferior STEMI: always check right-sided leads (V4R) for RV infarction.",
                    "Posterior STEMI: ST depression V1–V2 + tall R V1 = posterior wall injury; do posterior leads (V7–V9).",
                    "Time from symptom onset to reperfusion is the most important outcome predictor.",
                ],
                "ecg_fn": lambda st=0.35: make_strip(5.0, hr=80, st=st, q_amp=-0.35, t_amp=0.45, r_amp=0.55),
                "sliders": [{"label": "ST elevation (mV)", "key": "st", "min": 0.0, "max": 0.70, "default": 0.35, "step": 0.05}],
                "quiz": [
                    {
                        "q": "Which leads show ST elevation in an inferior STEMI?",
                        "opts": ["V1–V4", "I, aVL, V5–V6", "II, III, aVF", "V1–V2 (ST depression)"],
                        "ans": 2,
                        "exp": "Inferior STEMI affects leads II, III, and aVF (facing the inferior wall of the LV, supplied by the RCA). Reciprocal ST depression typically appears in I and aVL.",
                    },
                    {
                        "q": "Hyperacute T waves in the context of acute chest pain represent:",
                        "opts": ["Old infarction", "The earliest ECG change in STEMI", "Bundle branch block", "Normal variant"],
                        "ans": 1,
                        "exp": "Tall, broad, peaked hyperacute T waves are the earliest ECG manifestation of acute STEMI, appearing within minutes of occlusion before ST elevation develops. They reflect acute subendocardial ischaemia.",
                    },
                ],
            },
            {
                "id": "nstemi",
                "title": "NSTEMI / Unstable Angina",
                "description": """
**NSTEMI** (Non-ST-Elevation MI) and **unstable angina** are caused by partial occlusion or
supply-demand mismatch causing subendocardial ischaemia. The ECG shows ST depression and/or
T-wave inversions (or may be normal) — **but never the ST elevation** of full-thickness (transmural) injury.
Troponin rise distinguishes NSTEMI from unstable angina.
""",
                "features": [
                    "Horizontal or downsloping ST depression ≥ 0.5–1 mm",
                    "T-wave inversion in the ischaemic territory",
                    "No ST elevation (by definition)",
                    "ECG may be normal in up to 30% of NSTEMI",
                    "New LBBB or dynamic ECG changes increase concern",
                ],
                "pearls": [
                    "ST depression in V1–V4 may represent posterior STEMI (mirror image) — obtain V7–V9.",
                    "Diffuse ST depression + ST elevation in aVR = left main or proximal LAD occlusion.",
                    "Wellens syndrome (deep T inversions V2–V3 after angina) = critical LAD stenosis.",
                    "Dynamic ECG changes (changing at rest) = high risk ACS.",
                ],
                "ecg_fn": lambda: make_strip(5.0, hr=85, st=-0.18, t_invert=True, t_amp=0.25),
                "sliders": [],
                "quiz": [
                    {
                        "q": "In NSTEMI, the ECG most characteristically shows:",
                        "opts": ["ST elevation in two contiguous leads", "Sawtooth flutter waves", "Horizontal ST depression and/or T inversion", "Wide QRS tachycardia"],
                        "ans": 2,
                        "exp": "NSTEMI produces subendocardial ischaemia, manifesting as horizontal or downsloping ST depression and/or T-wave inversions. ST elevation is absent (distinguishing it from STEMI).",
                    },
                ],
            },
            {
                "id": "rv_infarction",
                "title": "Right Ventricular Infarction",
                "description": """
**RV infarction** occurs in ~30% of inferior STEMIs (right coronary artery supplies both the inferior
LV and the RV). It should be suspected in all inferior STEMIs. The clinical triad:
**hypotension + raised JVP + clear lung fields** after inferior MI. Treatment: volume, not diuretics.
""",
                "features": [
                    "ST elevation ≥ 1 mm in V4R (right-sided lead V4R is most sensitive)",
                    "Inferior STEMI (II, III, aVF) + right-sided ST elevation",
                    "ST elevation V1 > V2 (can be a clue)",
                    "Clinical: hypotension, elevated JVP, clear lungs (Bezold-Jarisch triad)",
                ],
                "pearls": [
                    "Always obtain right-sided leads (V3R–V6R) in inferior STEMI.",
                    "ST elevation in V4R is highly sensitive and specific for RV MI.",
                    "Avoid nitrates, diuretics — RV is preload-dependent; give IV fluids.",
                    "V4R changes may resolve within hours — record early.",
                ],
                "ecg_fn": lambda: make_strip(5.0, hr=78, st=0.30, q_amp=-0.30, r_amp=0.60),
                "sliders": [],
                "quiz": [
                    {
                        "q": "Which lead finding is most sensitive for RV infarction?",
                        "opts": ["ST elevation in V2", "ST elevation in V4R (right-sided lead)", "Deep Q waves in III", "T inversion in V1–V3"],
                        "ans": 1,
                        "exp": "ST elevation ≥ 1 mm in V4R is the most sensitive and specific sign of RV infarction. Right-sided leads (V3R–V6R) must be obtained in all cases of inferior STEMI to detect RV involvement.",
                    },
                ],
            },
        ],
    },
    # ════════════════════════════════════════════════════════════════════════
    # SECTION 8 — VENTRICULAR RHYTHMS
    # ════════════════════════════════════════════════════════════════════════
    {
        "section": "⚡ Ventricular Rhythms",
        "topics": [
            {
                "id": "pvcs",
                "title": "Premature Ventricular Contractions (PVCs)",
                "description": """
**PVCs** originate below the bundle of His and spread slowly via myocardium, producing a **broad,
bizarre QRS** (≥ 0.12 s) not preceded by a P wave. They are usually followed by a **full compensatory
pause** (the SA node is not reset). Frequent PVCs (> 10,000/day) or certain morphologies can
suppress LV function over time.
""",
                "features": [
                    "Early, wide (≥ 0.12 s) bizarre QRS not preceded by a P wave",
                    "T wave deflection opposite to main QRS deflection (discordant)",
                    "Full compensatory pause (pre + post PVC = 2 × normal RR)",
                    "Fixed coupling interval (unifocal PVCs look identical)",
                    "Bigeminy: every other beat is PVC; trigeminy: every third",
                    "Multifocal PVCs: ≥ 2 different morphologies",
                ],
                "pearls": [
                    "Frequent PVCs (> 20% of beats) → consider PVC-induced cardiomyopathy.",
                    "R-on-T PVC: PVC falling on T wave → can trigger VT/VF (especially in acute MI).",
                    "Benign PVCs: disappear with exercise, no structural heart disease.",
                    "Malignant PVCs: complex (multifocal, runs, R-on-T), in setting of structural heart disease.",
                ],
                "ecg_fn": lambda: make_strip(7.0, hr=72,
                    per_beat_overrides=[{}, {}, {}, {"pvc": True, "no_p": True, "r_amp": 1.3, "qrs_dur": 0.16}, {}, {}, {}, {"pvc": True, "no_p": True, "r_amp": 1.3, "qrs_dur": 0.16}]),
                "sliders": [],
                "quiz": [
                    {
                        "q": "A PVC is distinguished from a PAC by:",
                        "opts": ["Wide bizarre QRS + no preceding P wave + compensatory pause", "Narrow QRS and non-compensatory pause", "Early beat with P' wave", "Regular rhythm"],
                        "ans": 0,
                        "exp": "PVCs: wide bizarre QRS (≥ 0.12 s), no preceding P wave (origin below AV node), full compensatory pause (SA node not reset). PACs: narrow QRS (usually), preceding P' wave, non-compensatory pause.",
                    },
                ],
            },
            {
                "id": "vt",
                "title": "Ventricular Tachycardia (VT)",
                "description": """
**VT** is a wide-complex tachycardia (WCT) originating in the ventricles, rate ≥ 100 bpm.
It is the most dangerous sustained arrhythmia and must be assumed in any WCT until proved otherwise.
Key ECG features favouring VT over SVT with aberrancy include: AV dissociation, concordance in
precordial leads, extreme axis, northwest axis, and morphology criteria.
""",
                "features": [
                    "Wide QRS tachycardia (≥ 0.12 s), rate 100–250 bpm",
                    "AV dissociation: P waves independent of QRS (proves VT)",
                    "Capture beats: normal narrow QRS amid WCT (sinus captures ventricle — proves dissociation)",
                    "Fusion beats: intermediate QRS morphology (partial capture)",
                    "Positive concordance V1–V6 (all positive) → VT",
                    "Negative concordance V1–V6 (all negative) → strongly favours VT",
                ],
                "pearls": [
                    "**Brugada algorithm**: (1) Absence of RS in all precordial leads → VT; (2) RS > 100 ms → VT; (3) AV dissociation → VT; (4) LBBB/RBBB morphology criteria.",
                    "If haemodynamically unstable wide-complex tachycardia → treat as VT, cardiovert.",
                    "Verapamil/diltiazem are contraindicated in VT (may cause VF).",
                    "Idiopathic VT in structurally normal heart: fascicular VT (right axis, LBBB), RVOT VT (LBBB, inferior axis).",
                ],
                "ecg_fn": lambda hr=160: make_strip(5.0, hr=hr, no_p=True, wide_qrs=True, qrs_dur=0.14, r_amp=1.3, s_amp=-0.4),
                "sliders": [{"label": "VT Rate (bpm)", "key": "hr", "min": 100, "max": 250, "default": 160, "step": 10}],
                "quiz": [
                    {
                        "q": "Which finding proves VT (not SVT with aberrancy) in a wide-complex tachycardia?",
                        "opts": ["Wide QRS > 0.12 s", "Rate > 150 bpm", "AV dissociation", "Regular rhythm"],
                        "ans": 2,
                        "exp": "AV dissociation (P waves marching independently through the WCT) proves ventricular origin. SVT involves coordinated atrio-ventricular conduction and cannot produce true AV dissociation.",
                    },
                    {
                        "q": "In a haemodynamically unstable wide-complex tachycardia, the first treatment should be:",
                        "opts": ["IV adenosine", "IV verapamil", "IV amiodarone", "Immediate synchronised DC cardioversion"],
                        "ans": 3,
                        "exp": "Haemodynamic instability (hypotension, altered consciousness, pulmonary oedema) in any tachycardia = immediate synchronised DC cardioversion. Verapamil should be avoided as it can cause VF in VT.",
                    },
                ],
            },
            {
                "id": "torsades",
                "title": "Torsades de Pointes",
                "description": """
**Torsades de Pointes** ('twisting of the points') is a **polymorphic VT** characterised by QRS
complexes that progressively rotate around the baseline, creating a distinctive spindle-shaped amplitude
envelope. It is almost always associated with **prolonged QTc** (acquired or congenital). It frequently
self-terminates but can degenerate into VF.
""",
                "features": [
                    "Polymorphic VT: QRS axis rotates, amplitude waxes and wanes",
                    "Sinusoidal twisting of QRS around the baseline ('twisting of the points')",
                    "Rate 200–250 bpm",
                    "Usually preceded by prolonged QTc and/or long-short-long RR sequence",
                    "Short episodes self-terminate; sustained → VF risk",
                ],
                "pearls": [
                    "Triggers: QTc > 500 ms, drugs (class Ia/III antiarrhythmics, antipsychotics, macrolides), hypokalaemia, hypomagnesaemia.",
                    "Treatment: IV magnesium sulphate (even if Mg normal), overdrive pacing, correct electrolytes.",
                    "Avoid class Ia antiarrhythmics (procainamide, quinidine) — worsen QTc.",
                    "Congenital LQTS: Romano-Ward (AD), Jervell-Lange-Nielsen (AR + deafness).",
                ],
                "ecg_fn": lambda: make_torsades(duration=5.0, hr=215),
                "sliders": [],
                "quiz": [
                    {
                        "q": "The first-line treatment for Torsades de Pointes is:",
                        "opts": ["IV procainamide", "IV magnesium sulphate", "IV verapamil", "Oral amiodarone"],
                        "ans": 1,
                        "exp": "IV magnesium sulphate (2 g IV bolus) is first-line for Torsades de Pointes, regardless of serum magnesium level. It stabilises the cardiac membrane and terminates the arrhythmia.",
                    },
                ],
            },
            {
                "id": "brugada",
                "title": "Brugada Syndrome",
                "description": """
**Brugada syndrome** is an inherited channelopathy (SCN5A mutation, autosomal dominant) causing
abnormal sodium channel function. It produces a characteristic ECG pattern in V1–V2 and confers risk
of **sudden cardiac death from VF**, especially during fever or at rest/sleep.

**Type 1 (diagnostic)**: Coved pattern — ST elevation ≥ 2 mm with downward slope, ending in inverted T.
**Type 2**: Saddle-back pattern — J-point elevation ≥ 2 mm, ST ≥ 0.5 mm, positive or biphasic T.
""",
                "features": [
                    "Type 1: ≥ 2 mm coved ST elevation in V1 (or V2) with RBBB morphology",
                    "Type 1: Downsloping ST segment ending in inverted T",
                    "Type 2: Saddle-back (elevated J-point, ST not downsloping, upright T)",
                    "Only Type 1 is diagnostic (spontaneous or after sodium channel blocker provocation)",
                    "Normal ECG at baseline possible — fever, drugs can unmask the pattern",
                ],
                "pearls": [
                    "Male predominance (8:1); most events during sleep (vagal tone) or fever.",
                    "ICD is the only proven treatment for high-risk Brugada syndrome.",
                    "Fever can unmask Brugada pattern — treat fever aggressively in affected patients.",
                    "Avoid sodium channel blockers (class Ic antiarrhythmics, tricyclics, cocaine).",
                    "Provocative test with IV ajmaline or flecainide reveals pattern in concealed cases.",
                ],
                "ecg_fn": lambda: make_strip(5.0, hr=65, brugada=True, qrs_dur=0.13),
                "sliders": [],
                "quiz": [
                    {
                        "q": "The Brugada Type 1 pattern is characterised by:",
                        "opts": ["Saddle-back ST elevation with upright T in V1", "Coved ST elevation ≥ 2 mm with downsloping ST and inverted T in V1", "ST depression V1–V2 with tall R wave", "LBBB morphology"],
                        "ans": 1,
                        "exp": "Type 1 Brugada: coved (downsloping) ST elevation ≥ 2 mm in V1 (or V2) with RBBB-like morphology, ending in an inverted T wave. This is the only diagnostic pattern (Type 2 saddle-back is non-diagnostic).",
                    },
                ],
            },
        ],
    },
    # ════════════════════════════════════════════════════════════════════════
    # SECTION 9 — MISCELLANEOUS EFFECTS
    # ════════════════════════════════════════════════════════════════════════
    {
        "section": "🧪 Miscellaneous Effects",
        "topics": [
            {
                "id": "hyperkalemia",
                "title": "Hyperkalemia",
                "description": """
**Hyperkalaemia** affects all phases of the cardiac action potential. ECG changes progress with
rising serum potassium and can be life-threatening. The classic progression:
1. **Peaked T waves** (K 5.5–6.0)
2. **P wave flattening/disappearance** (K 6.0–7.0)
3. **PR prolongation + QRS widening** (K 7.0–8.0)
4. **Sine wave pattern** (K > 8.0) → VF
""",
                "features": [
                    "Tall, narrow, symmetric (tent-shaped) T waves — earliest sign",
                    "P wave flattening then absence",
                    "PR interval prolongation",
                    "Progressive QRS widening (bundle branch block pattern)",
                    "Sine wave pattern: QRS merges with T → imminent VF risk",
                    "Bradycardia, AV block",
                ],
                "pearls": [
                    "Calcium gluconate/chloride stabilises cardiac membrane immediately (does not lower K).",
                    "Insulin + dextrose, sodium bicarbonate, salbutamol → shift K intracellularly.",
                    "Peaked T waves: DDx hyperkalaemia vs early MI (hyperacute T) — check electrolytes.",
                    "ECG changes do not correlate perfectly with K level — treat based on both.",
                ],
                "ecg_fn": lambda k=6.5: make_strip(5.0, hr=65,
                    peaked_t=(k >= 5.5), t_amp=0.35 + (k - 5.5) * 0.12,
                    p_amp=max(0.15 - (k - 5.0) * 0.08, 0.0),
                    qrs_dur=0.08 + max(k - 6.5, 0) * 0.025,
                    sine_wave=(k >= 8.5)),
                "sliders": [{"label": "Serum K⁺ (mEq/L)", "key": "k", "min": 3.5, "max": 9.0, "default": 6.5, "step": 0.5}],
                "quiz": [
                    {
                        "q": "The earliest ECG change in hyperkalaemia is:",
                        "opts": ["Wide QRS", "Absent P waves", "Tall narrow symmetric (peaked) T waves", "Sine wave pattern"],
                        "ans": 2,
                        "exp": "Tall, narrow, symmetric (tent-shaped or peaked) T waves are the earliest ECG manifestation of hyperkalaemia, typically appearing at K > 5.5 mEq/L. They reflect accelerated ventricular repolarisation.",
                    },
                    {
                        "q": "The immediate treatment to stabilise the cardiac membrane in severe hyperkalaemia is:",
                        "opts": ["Sodium bicarbonate", "Insulin + dextrose", "IV calcium gluconate", "Haemodialysis"],
                        "ans": 2,
                        "exp": "IV calcium gluconate (or calcium chloride) immediately stabilises the cardiac membrane by raising the threshold potential, countering hyperkalaemia's depolarising effects. It does NOT lower serum potassium.",
                    },
                ],
            },
            {
                "id": "hypokalemia",
                "title": "Hypokalemia",
                "description": """
**Hypokalaemia** prolongs ventricular repolarisation, creating prominent U waves and flattening T waves.
Severe hypokalaemia increases the risk of **Torsades de Pointes** (QTc prolongation) and other
ventricular arrhythmias. It also potentiates digoxin toxicity.
""",
                "features": [
                    "Prominent U wave (> 1 mm, often taller than T wave)",
                    "T wave flattening or inversion",
                    "ST depression",
                    "Apparent QT prolongation (actually QU prolongation — T-U fusion)",
                    "Increased PR interval",
                    "Ventricular ectopy, risk of Torsades de Pointes",
                ],
                "pearls": [
                    "T-U fusion can mimic prolonged QTc — the 'QT' may actually be QU.",
                    "Correct K and Mg together — hypomagnesaemia causes refractory hypokalaemia.",
                    "Hypokalemia + digoxin = increased risk of digoxin toxicity (bidirectional VT).",
                    "Common causes: diuretics, vomiting, diarrhoea, renal tubular acidosis, Conn's syndrome.",
                ],
                "ecg_fn": lambda: make_strip(6.0, hr=70, u_amp=0.28, t_amp=0.10, st=-0.06),
                "sliders": [],
                "quiz": [
                    {
                        "q": "The hallmark ECG feature of hypokalaemia is:",
                        "opts": ["Peaked T waves", "Prominent U waves and T-wave flattening", "Widened QRS", "P wave disappearance"],
                        "ans": 1,
                        "exp": "Hypokalaemia produces prominent U waves (often > T wave amplitude), T wave flattening, and ST depression. The apparent 'QT prolongation' is often QU prolongation from T-U fusion.",
                    },
                ],
            },
            {
                "id": "wpw",
                "title": "WPW — Pre-excitation",
                "description": """
**Wolff-Parkinson-White (WPW)** syndrome involves an accessory pathway (Bundle of Kent) connecting
atria to ventricles, bypassing the AV node. During sinus rhythm, ventricular activation is
**dual**: via the accessory pathway (fast, producing the delta wave) and via the AV node.
This creates: **short PR + delta wave + wide QRS**. The risk: rapid AF conducted via the accessory
pathway → VF.
""",
                "features": [
                    "Short PR interval (< 0.12 s)",
                    "Delta wave: slurred initial upstroke of QRS",
                    "Wide QRS (≥ 0.12 s) — due to pre-excitation contribution",
                    "Secondary ST-T changes (discordant to delta/QRS direction)",
                    "In AFib: rapid irregular wide-complex tachycardia (delta conducts fast)",
                ],
                "pearls": [
                    "WPW pattern (ECG) ≠ WPW syndrome (pattern + symptoms/arrhythmias).",
                    "AVRT (atrioventricular re-entrant tachycardia): narrow complex (orthodromic, most common) or wide complex (antidromic).",
                    "AFib + WPW: avoid AV nodal blockers (adenosine, verapamil, digoxin, beta-blockers) — may accelerate accessory pathway conduction → VF.",
                    "Catheter ablation of the accessory pathway is curative.",
                ],
                "ecg_fn": lambda: make_strip(5.0, hr=72, delta=True, pr=0.10),
                "sliders": [],
                "quiz": [
                    {
                        "q": "The triad of WPW on ECG is:",
                        "opts": ["Long PR + narrow QRS + tall T", "Short PR + delta wave + wide QRS", "Short PR + normal QRS + no delta wave", "Long QT + T inversion"],
                        "ans": 1,
                        "exp": "WPW produces: (1) short PR < 0.12 s (bypass of AV node delay), (2) delta wave (slurred QRS upstroke from early ventricular pre-excitation), (3) wide QRS (total depolarisation wider due to dual activation).",
                    },
                    {
                        "q": "In a patient with known WPW who develops rapid AFib, which drug should be AVOIDED?",
                        "opts": ["IV procainamide", "IV verapamil", "DC cardioversion", "IV amiodarone"],
                        "ans": 1,
                        "exp": "Verapamil (and other AV nodal blockers: adenosine, digoxin, beta-blockers) should be avoided in AFib + WPW. By blocking the AV node, they force all conduction down the accessory pathway, which can conduct at very fast rates (200–300 bpm), potentially degenerating into VF.",
                    },
                ],
            },
            {
                "id": "pericarditis",
                "title": "Pericarditis",
                "description": """
**Pericarditis** causes inflammation of the pericardium, which spreads to the epicardial surface,
creating **diffuse ST elevation** (the entire ventricular surface is injured). The ST elevation is
characteristically **saddle-shaped (concave up)** and diffuse (not following a coronary distribution).
**PR depression** in multiple leads (and PR elevation in aVR) is a highly specific sign.
""",
                "features": [
                    "Diffuse concave (saddle-shaped) ST elevation in most leads except aVR, V1",
                    "PR depression in most leads (reciprocal: PR elevation in aVR)",
                    "Absence of reciprocal ST depression (unlike STEMI)",
                    "T-wave inversion develops late (after ST normalises)",
                    "Stage I: ST elevation + PR depression; Stage II: normalisation; Stage III: T inversion; Stage IV: normalisation",
                ],
                "pearls": [
                    "ST elevation in aVR can mimic global ischaemia — PR depression + saddle shape distinguishes pericarditis.",
                    "Causes: viral (most common), autoimmune (SLE, RA), uraemia, TB, post-MI (Dressler's).",
                    "Spodick's sign: downward slope of the TP segment — helpful clue.",
                    "Treat with NSAIDs + colchicine; steroids increase recurrence.",
                ],
                "ecg_fn": lambda: make_strip(5.0, hr=88, st=0.20, pr_depression=True, t_amp=0.22),
                "sliders": [],
                "quiz": [
                    {
                        "q": "Pericarditis is distinguished from STEMI by which ECG feature?",
                        "opts": ["ST elevation", "Pathological Q waves", "Diffuse saddle-shaped ST elevation with PR depression (no reciprocal changes)", "T wave inversion"],
                        "ans": 2,
                        "exp": "Pericarditis: diffuse concave ST elevation (not following one coronary artery distribution), PR depression, and absence of reciprocal ST depression. STEMI: focal ST elevation following a coronary territory, reciprocal depression, eventual Q waves.",
                    },
                ],
            },
            {
                "id": "hypothermia",
                "title": "Hypothermia",
                "description": """
**Hypothermia** (core temp < 35°C) slows all cardiac conduction. The characteristic ECG finding is the
**Osborn (J) wave** — a positive deflection at the J point (junction of QRS and ST segment), best seen in
V4–V6 and II. All intervals are prolonged. Severe hypothermia risks atrial and ventricular fibrillation.
""",
                "features": [
                    "Osborn (J) wave: positive notch at J point — pathognomonic of hypothermia",
                    "Sinus bradycardia (often < 50 bpm)",
                    "Prolonged PR, QRS, and QT intervals",
                    "Slow AF or atrial flutter common",
                    "Ventricular fibrillation at temps < 28°C",
                    "Tremor artefact from shivering",
                ],
                "pearls": [
                    "Osborn wave amplitude correlates with degree of hypothermia.",
                    "Osborn waves may also occur in hypercalcaemia, early repolarisation, and SAH.",
                    "Active internal rewarming needed for core temp < 30°C.",
                    "'No one is dead until warm and dead' — resuscitate until core temp > 35°C.",
                ],
                "ecg_fn": lambda: make_strip(6.0, hr=42, pr=0.22, osborn=True, t_amp=0.28),
                "sliders": [],
                "quiz": [
                    {
                        "q": "The Osborn (J) wave, characteristic of hypothermia, appears as:",
                        "opts": ["Negative deflection before the QRS", "A positive notch at the J point (QRS-ST junction)", "Inverted T wave in V1–V3", "Sawtooth baseline"],
                        "ans": 1,
                        "exp": "The Osborn wave (J wave) is a characteristic positive deflection occurring at the J point (end of QRS / start of ST segment), best seen in lateral and inferior leads. It is pathognomonic of hypothermia.",
                    },
                ],
            },
            {
                "id": "digitalis",
                "title": "Digitalis (Digoxin) Effects & Toxicity",
                "description": """
**Digoxin** affects the ECG in two ways:
1. **Therapeutic effect**: reverse tick-mark ST depression ('sagging' or scooped ST), shortened QT, slowed
ventricular rate in AF.
2. **Toxicity**: almost any arrhythmia can occur, but classic toxicity patterns include
PAT with block, accelerated junctional rhythm, bidirectional VT, and regularisation of AF.
""",
                "features": [
                    "Therapeutic: scooped/sagging ST depression ('reverse tick sign'), shortened QT",
                    "Therapeutic: PR prolongation (AV nodal slowing)",
                    "Toxicity: PAT with block (atrial tachycardia + AV block = classic)",
                    "Toxicity: accelerated junctional rhythm",
                    "Toxicity: bidirectional VT (alternating QRS axis) — highly specific",
                    "Toxicity: ventricular ectopy (PVCs, VT), AV block",
                ],
                "pearls": [
                    "Digoxin toxicity is enhanced by hypokalemia — maintain K > 4 mEq/L in patients on digoxin.",
                    "Narrow therapeutic window: toxicity can occur at 'therapeutic' levels.",
                    "Digibind (digoxin-specific antibody fragments) for severe toxicity.",
                    "Avoid cardioversion in digoxin toxicity — risk of VF.",
                ],
                "ecg_fn": lambda: make_strip(5.0, hr=68, st=-0.12, t_amp=0.15),
                "sliders": [],
                "quiz": [
                    {
                        "q": "The 'reverse tick sign' (scooped ST depression) is characteristic of:",
                        "opts": ["Digoxin effect (therapeutic)", "STEMI", "Hyperkalaemia", "Pericarditis"],
                        "ans": 0,
                        "exp": "The reverse tick sign (also called 'hockey stick' or scooped ST depression) is the characteristic therapeutic ECG effect of digoxin. It is not a sign of toxicity but indicates the drug is on board.",
                    },
                ],
            },
            {
                "id": "dextrocardia",
                "title": "Dextrocardia & Lead Misplacement",
                "description": """
**Dextrocardia** is a congenital anomaly where the heart sits in the right side of the chest.
The ECG is a mirror image of normal. **Lead misplacement** (LA-RA reversal) can mimic dextrocardia
but affects only the limb leads. The key distinction: in dextrocardia, R-wave progression is also
reversed (decreasing V1→V6); in lead misplacement, precordial R-wave progression is normal.
""",
                "features": [
                    "Global negative P, QRS, T in lead I (inverted)",
                    "Reversed R-wave progression: tall R in V1, decreasing to small in V6",
                    "Lead misplacement (LA-RA swap): negative in I, but normal R-wave progression",
                    "Dextrocardia on chest X-ray confirms diagnosis",
                ],
                "pearls": [
                    "Reverse all limb leads AND place precordial leads on right side to get true ECG in dextrocardia.",
                    "Lead misplacement is a common reversible cause of 'dextrocardia-like' ECG.",
                    "Situs inversus: dextrocardia + mirror image of all organs.",
                ],
                "ecg_fn": lambda: make_strip(5.0, hr=72, r_amp=-0.8, p_amp=-0.10, t_amp=-0.25, s_amp=0.15),
                "sliders": [],
                "quiz": [
                    {
                        "q": "To distinguish dextrocardia from LA-RA lead misplacement:",
                        "opts": ["Check the PR interval", "Check R-wave progression in precordial leads", "Check QTc", "Check heart rate"],
                        "ans": 1,
                        "exp": "In true dextrocardia, precordial R-wave progression is also reversed (tall R in V1, declining to V6). In LA-RA lead misplacement, limb leads are affected but precordial R-wave progression is normal.",
                    },
                ],
            },
            {
                "id": "sinus_arrhythmia",
                "title": "Sinus Arrhythmia",
                "description": """
**Sinus arrhythmia** is a normal variant where the sinus rate varies cyclically with respiration
— rate increases with inspiration (decreased vagal tone) and decreases with expiration.
It is common in children and young adults. All P waves are identical (sinus origin), PR interval
is constant, and variation is physiological (> 10% RR variation).
""",
                "features": [
                    "Cyclically varying RR intervals (respiratory pattern)",
                    "All P waves identical (sinus morphology) — PR constant",
                    "Rate increases on inspiration, decreases on expiration",
                    "RR variation > 10%",
                    "Normal finding in young people and athletes",
                ],
                "pearls": [
                    "Sinus arrhythmia is benign — no treatment required.",
                    "Non-respiratory sinus arrhythmia (not linked to breathing): more worrying, may indicate sinus node disease.",
                    "Decreased heart rate variability (HRV) — loss of sinus arrhythmia — is associated with autonomic neuropathy and increased cardiac mortality.",
                ],
                "ecg_fn": lambda: make_strip(7.0, hr=72, rhythm="sinus_arrhythmia"),
                "sliders": [],
                "quiz": [
                    {
                        "q": "Sinus arrhythmia differs from atrial fibrillation in that:",
                        "opts": ["P waves are absent in sinus arrhythmia", "P waves are identical (sinus) and PR is constant in sinus arrhythmia", "QRS is wide in sinus arrhythmia", "Rate is faster in sinus arrhythmia"],
                        "ans": 1,
                        "exp": "Sinus arrhythmia has normal sinus P waves (identical morphology, constant PR interval) with cyclically varying RR intervals. AFib has absent distinct P waves and completely irregular (not cyclic) RR intervals.",
                    },
                ],
            },
        ],
    },
]


# ── localStorage persistence ──────────────────────────────────────────────────

def _storage_load():
    """Read saved progress from localStorage into session state (once per session)."""
    if st.session_state.get("_storage_loaded"):
        return
    raw = st_javascript(f"localStorage.getItem('{_STORAGE_KEY}') || 'null'")
    # raw == 0 (int) means the JS component hasn't reported back yet — wait.
    if not isinstance(raw, str):
        return
    st.session_state["_storage_loaded"] = True
    if raw == "null":
        return
    try:
        data = json.loads(raw)
        st.session_state["reviewed"] = set(data.get("reviewed", []))
        st.session_state["quiz_state"] = data.get("quiz_state", {})
    except Exception:
        pass


def _storage_save():
    """Write current progress to localStorage."""
    payload = {
        "reviewed": list(st.session_state.get("reviewed", set())),
        "quiz_state": st.session_state.get("quiz_state", {}),
    }
    # Use JS template literal (backticks) so we don't need to escape JSON quotes.
    safe = json.dumps(payload).replace("`", "\\`")
    st_javascript(f"localStorage.setItem('{_STORAGE_KEY}', `{safe}`); 0")


# ── Session state initialisation ─────────────────────────────────────────────

def _init_state():
    if "current_topic" not in st.session_state:
        st.session_state["current_topic"] = None
    if "quiz_state" not in st.session_state:
        st.session_state["quiz_state"] = {}
    if "reviewed" not in st.session_state:
        st.session_state["reviewed"] = set()
    if "search_query" not in st.session_state:
        st.session_state["search_query"] = ""


# Load before init so that loaded values take priority over empty defaults.
_storage_load()
_init_state()


# ── Helpers ───────────────────────────────────────────────────────────────────

def _all_topics():
    """Return flat list of (section_name, topic_dict)."""
    topics = []
    for sec in CURRICULUM:
        for t in sec["topics"]:
            topics.append((sec["section"], t))
    return topics


def _total_topics():
    return sum(len(s["topics"]) for s in CURRICULUM)


def _find_topic(topic_id):
    for sec in CURRICULUM:
        for t in sec["topics"]:
            if t["id"] == topic_id:
                return sec["section"], t
    return None, None


def _get_slider_val(key, topic_id, default):
    state_key = f"slider_{topic_id}_{key}"
    return st.session_state.get(state_key, default)


# ── Sidebar ───────────────────────────────────────────────────────────────────

def render_sidebar():
    with st.sidebar:
        st.markdown("## 🫀 ECG Teaching App")

        query = st.text_input("🔍 Search topics", value=st.session_state["search_query"], key="search_input", label_visibility="collapsed", placeholder="Search topics…")
        st.session_state["search_query"] = query.lower().strip()

        reviewed = st.session_state["reviewed"]
        total = _total_topics()
        st.progress(len(reviewed) / total, text=f"{len(reviewed)}/{total} topics reviewed")

        st.markdown("---")

        for sec in CURRICULUM:
            with st.expander(sec["section"], expanded=False):
                for t in sec["topics"]:
                    if query and query not in t["title"].lower():
                        continue
                    is_active = st.session_state["current_topic"] == t["id"]
                    done_mark = "✅ " if t["id"] in reviewed else ""
                    label = f"{'▶ ' if is_active else ''}{done_mark}{t['title']}"
                    if st.button(label, key=f"nav_{t['id']}"):
                        st.session_state["current_topic"] = t["id"]
                        reviewed.add(t["id"])
                        st.rerun()

        st.markdown("---")
        if st.button("🏠 Home"):
            st.session_state["current_topic"] = None
            st.rerun()


# ── Home page ─────────────────────────────────────────────────────────────────

def render_home():
    st.title("🫀 ECG Teaching App")
    st.markdown("""
Welcome! This app teaches ECG interpretation structured around a comprehensive clinical syllabus.

**How to use:**
1. Navigate the sections in the sidebar
2. Each topic has three tabs: **Learn** (content + interactive ECG), **Key Features** (criteria), and **Quiz**
3. Track your progress with the sidebar progress bar

**Coverage:**
""")
    cols = st.columns(3)
    for i, sec in enumerate(CURRICULUM):
        with cols[i % 3]:
            st.markdown(f"**{sec['section']}**")
            for t in sec["topics"]:
                mark = "✅" if t["id"] in st.session_state["reviewed"] else "○"
                st.markdown(f"{mark} {t['title']}")
    st.markdown("---")
    st.info("Select a topic from the sidebar to begin.")


# ── Topic rendering ───────────────────────────────────────────────────────────

def render_topic(section_name, topic):
    tid = topic["id"]

    st.markdown(f"<small style='color:#666'>{section_name}</small>", unsafe_allow_html=True)
    st.title(topic["title"])

    tab_learn, tab_ecg, tab_features, tab_quiz = st.tabs(["📖 Learn", "📈 ECG Strip", "📋 Key Features", "🎯 Quiz"])

    with tab_learn:
        _render_learn(topic)

    with tab_ecg:
        _render_ecg(topic)

    with tab_features:
        _render_features(topic)

    with tab_quiz:
        _render_quiz(topic)


def _render_learn(topic):
    # Sliders (if any) live above the description so they affect the ECG tab reactively
    slider_vals = {}
    if topic.get("sliders"):
        st.markdown("#### Interactive Parameters")
        cols = st.columns(len(topic["sliders"]))
        for i, sl in enumerate(topic["sliders"]):
            state_key = f"slider_{topic['id']}_{sl['key']}"
            default = st.session_state.get(state_key, sl["default"])
            with cols[i]:
                val = st.slider(sl["label"], sl["min"], sl["max"], default, sl["step"], key=state_key)
            slider_vals[sl["key"]] = val
        st.markdown("---")

    st.markdown(topic["description"])

    if topic.get("pearls"):
        st.markdown('<div class="pearl-box">', unsafe_allow_html=True)
        st.markdown("**⚡ Clinical Pearls**")
        for p in topic["pearls"]:
            st.markdown(f"- {p}")
        st.markdown("</div>", unsafe_allow_html=True)


def _render_ecg(topic):
    tid = topic["id"]

    # Build kwargs from sliders
    slider_vals = {}
    for sl in topic.get("sliders", []):
        state_key = f"slider_{tid}_{sl['key']}"
        slider_vals[sl["key"]] = st.session_state.get(state_key, sl["default"])

    if topic.get("sliders"):
        st.caption("Adjust sliders in the **Learn** tab to update this trace.")

    # Call the ECG function
    try:
        ecg_fn = topic["ecg_fn"]
        if slider_vals:
            t, y = ecg_fn(**slider_vals)
        else:
            t, y = ecg_fn()
    except Exception as e:
        st.error(f"ECG generation error: {e}")
        return

    fig = plot_strip(t, y, title=topic["title"])
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.caption(
        "Grid: large box = 0.2 s / 0.5 mV · small box = 0.04 s / 0.1 mV · speed 25 mm/s"
    )


def _render_features(topic):
    if topic.get("features"):
        st.markdown('<div class="feature-box">', unsafe_allow_html=True)
        st.markdown("**📋 Diagnostic Criteria / Key Features**")
        for f in topic["features"]:
            st.markdown(f"- {f}")
        st.markdown("</div>", unsafe_allow_html=True)


def _render_quiz(topic):
    tid = topic["id"]
    questions = topic.get("quiz", [])
    if not questions:
        st.info("No quiz questions for this topic yet.")
        return

    # Initialise quiz state
    if tid not in st.session_state["quiz_state"]:
        st.session_state["quiz_state"][tid] = {
            "current": 0,
            "answers": {},
            "score": 0,
            "done": False,
            "submitted": False,
        }

    qs = st.session_state["quiz_state"][tid]

    if qs["done"]:
        score = qs["score"]
        total = len(questions)
        pct = int(100 * score / total)
        if pct >= 70:
            st.success(f"✅ Score: {score}/{total} ({pct}%)")
        else:
            st.warning(f"Score: {score}/{total} ({pct}%) — review the explanations below")
        for qi, q in enumerate(questions):
            given = qs["answers"].get(qi, None)
            correct = given == q["ans"]
            with st.expander(f"Q{qi+1}: {q['q']}" + (" ✅" if correct else " ❌")):
                for j, opt in enumerate(q["opts"]):
                    prefix = "✅ " if j == q["ans"] else ("❌ " if j == given and not correct else "   ")
                    st.markdown(f"{prefix}{opt}")
                st.info(f"**Explanation:** {q['exp']}")
        if st.button("🔄 Retry Quiz", key=f"retry_{tid}"):
            del st.session_state["quiz_state"][tid]
            st.rerun()
        return

    qi = qs["current"]
    q = questions[qi]

    st.markdown(f"**Question {qi + 1} of {len(questions)}**")
    st.markdown(f"### {q['q']}")

    # After submission: show result and navigation — outside the Submit handler
    if qs["submitted"]:
        chosen_idx = qs["answers"].get(qi)
        correct = chosen_idx == q["ans"]
        for j, opt in enumerate(q["opts"]):
            prefix = "✅ " if j == q["ans"] else ("❌ " if j == chosen_idx and not correct else "　")
            st.markdown(f"{prefix} {opt}")
        if correct:
            st.success("✅ Correct!")
        else:
            st.error(f"❌ Incorrect. Correct answer: **{q['opts'][q['ans']]}**")
        st.info(f"**Explanation:** {q['exp']}")

        if qi + 1 < len(questions):
            if st.button("Next Question →", key=f"next_{tid}_{qi}"):
                qs["current"] += 1
                qs["submitted"] = False
                st.rerun()
        else:
            if st.button("See Results", key=f"finish_{tid}"):
                qs["done"] = True
                st.rerun()
        return

    # Question not yet submitted: show radio + submit button
    radio_key = f"quiz_{tid}_{qi}"
    choice = st.radio("Select your answer:", q["opts"], key=radio_key, index=None)

    if st.button("Submit", key=f"submit_{tid}_{qi}"):
        if choice is None:
            st.warning("Please select an answer before submitting.")
        else:
            chosen_idx = q["opts"].index(choice)
            qs["answers"][qi] = chosen_idx
            if chosen_idx == q["ans"]:
                qs["score"] += 1
            qs["submitted"] = True
            st.rerun()


# ── Main execution ────────────────────────────────────────────────────────────

# Save progress to localStorage on every rerun (only after a successful load
# so we never overwrite saved data with empty defaults on first render).
if st.session_state.get("_storage_loaded"):
    _storage_save()

render_sidebar()

current = st.session_state.get("current_topic")
if current is None:
    render_home()
else:
    section_name, topic = _find_topic(current)
    if topic is None:
        st.error("Topic not found.")
    else:
        render_topic(section_name, topic)
