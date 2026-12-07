#!/usr/bin/env python
"""Hebrew (RTL) version of the dataset gallery -> outputs/dataset_gallery/DATASETS_VISUAL_GUIDE_HE.pdf
+ one PNG per page in outputs/dataset_gallery/pages_he/.

    python src/make_dataset_gallery_he.py [--cache PICKLE]

Scan selection, slice extraction and image drawing are reused unchanged from make_dataset_gallery.py
(same seed -> same scans as the English PDF, which this script never touches). Only the text and the
page layout are new.

RTL text: matplotlib 3.11 applies the Unicode BiDi algorithm itself (libraqm), so strings stay in logical
order; `he()` prefixes each line with RLM (RTL paragraph direction) and wraps English/number runs
(IDs, tuples, HU ranges) in LRI..PDI isolates so they keep their internal left-to-right order.
Font: DejaVu Sans (has the full Hebrew block; DejaVu Sans Mono does not).
"""

from __future__ import annotations

import argparse
import pickle
import re
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import make_dataset_gallery as g  # noqa: E402

plt.rcParams["font.family"] = "DejaVu Sans"
OUT = Path("/workspace/outputs/dataset_gallery")
PAGES = OUT / "pages_he"
DPI = g.DPI
GREEN, RED, INK, GREY = "#1a7f37", "#c0392b", "#222222", "#444444"

# ------------------------------------------------------------------------------------------------ BiDi
# matplotlib >= 3.11 lays out text with libraqm/FriBiDi, i.e. it applies the Unicode BiDi algorithm itself
# (verified: logical "אל" renders with ל on the left). Pre-reordering with python-bidi would therefore
# reverse everything a second time. We pass LOGICAL text and only force the paragraph direction to RTL
# with a leading RLM per line -- otherwise a line starting with English (e.g. "CT חזה") gets an LTR base.
RLM, LRI, PDI = "\u200f", "\u2066", "\u2069"
assert tuple(int(x) for x in matplotlib.__version__.split(".")[:2]) >= (3, 11), "needs matplotlib's built-in BiDi"

# Runs of Latin letters / digits / technical punctuation (IDs, tuples, "HU [-1350, 150]", "C1–C7", "3.2 mL")
# are wrapped in LRI..PDI isolates so they stay one left-to-right unit; without this, UBA treats digits
# as RTL-ish for neutrals, so "101019_00001" shows as "00001_101019" and "(0.66, 0.66, 2.00)" reverses.
_LCH = r"A-Za-z0-9 \[\]\(\)\-–.,:/%+=×~<>²_'·*≈"
_LTR = re.compile(rf"[\[\(~]*(?:(?<![\u05d0-\u05ea])-?\d|\d|[A-Za-z])[{_LCH}]*")  # 'ל-43' is not -43
_PAIRS = {")": "(", "]": "["}


def _unmatched(core: str):
    """First bracket in `core` without a partner: (index, char), or None if balanced."""
    stack = []
    for i, ch in enumerate(core):
        if ch in "([":
            stack.append((i, ch))
        elif ch in _PAIRS:
            if stack and stack[-1][1] == _PAIRS[ch]:
                stack.pop()
            else:
                return i, ch
    return stack[0] if stack else None


def _trim(run: str) -> tuple[int, int]:
    """[s, e) of an LTR candidate run that is safe to isolate: no edge neutrals, balanced brackets.
    A bracket whose partner sits in the Hebrew text stays outside, e.g. `(ללא HU)` isolates only `HU`."""
    s, e = 0, len(run)
    while True:
        while s < e and run[s] == " ":
            s += 1
        while e > s and run[e - 1] in " ,.:;-–=/|([~":
            e -= 1
        bad = _unmatched(run[s:e])
        if bad is None:
            return s, e
        i, ch = bad
        if ch in "([" and i == 0:
            s += 1
        else:
            e = s + i


def he(s: str) -> str:
    """Logical Hebrew/English text -> RTL paragraph direction per line + isolated LTR runs.
    Text stays in logical order: matplotlib >= 3.11 (libraqm/FriBiDi) does the visual reordering."""
    out = []
    for line in s.split("\n"):
        parts, i = [], 0
        while (m := _LTR.search(line, i)) is not None:
            a, b = _trim(m.group(0))
            if b <= a:
                parts.append(line[i:m.start() + 1])
                i = m.start() + 1
                continue
            core = line[m.start() + a:m.start() + b]
            assert _unmatched(core) is None, core
            parts += [line[i:m.start() + a], LRI + core + PDI]
            i = m.start() + b
        parts.append(line[i:])
        out.append(RLM + "".join(parts))
    return "\n".join(out)


def T(ax_or_fig, x, y, s, **kw):
    return ax_or_fig.text(x, y, he(s), **kw)


# ------------------------------------------------------------------------------------- translations
RULES = [  # (English regex, Hebrew) -- applied to panel titles, scan labels and notes; full match required
    (r"Axial \(z=(\d+)\)", r"צירי (Axial), z=\1"),
    (r"Coronal \(y=(\d+)\)", r"עטרתי (Coronal), y=\1"),
    (r"Sagittal, right lung \(x=(\d+)\)", r"סגיטלי (Sagittal), ריאה ימנית, x=\1"),
    (r"Axial z=(\d+) \(largest lesion section\)", r"צירי, z=\1 (חתך הנגע הגדול ביותר)"),
    (r"Same \+ manual lesion contour \((\d+) mm²\)", r"אותו חתך + קו מתאר ידני של הנגע (\1 mm²)"),
    (r"Sagittal \(x=(\d+)\)", r"סגיטלי (Sagittal), x=\1"),
    (r"Axial z=(\d+) \(through pancreas\)", r"צירי, z=\1 (דרך הלבלב)"),
    (r"Axial z=(\d+) \(fracture slice\)", r"צירי, z=\1 (חתך השבר)"),
    (r"Same \+ RSNA fracture bounding box", r"אותו חתך + תיבת השבר של RSNA"),
    (r"Sagittal midline \(x=(\d+)\); dashed = axial level", r"סגיטלי אמצעי, x=\1; מקווקו = גובה החתך הצירי"),
    (r"Coronal \(y=(\d+)\); dashed = axial level", r"עטרתי, y=\1; מקווקו = גובה החתך הצירי"),
    (r"Axial z=(\d+) \(mid spine\)", r"צירי, z=\1 (אמצע עמוד השדרה)"),
    (r"Sagittal midline \(x=(\d+)\)", r"סגיטלי אמצעי, x=\1"),
    (r"Axial z=(\d+) \(upper-mid chest, pulmonary arteries\)", r"צירי, z=\1 (עורקי הריאה, חזה עליון-אמצעי)"),
    (r"Axial z=(\d+) \(largest lesion\)", r"צירי, z=\1 (הנגע הגדול ביותר)"),
    (r"Axial z=(\d+) \(centre\)", r"צירי, z=\1 (מרכז)"),
    (r"Axial z=(\d+)", r"צירי, z=\1"),
    (r"Same \+ expert csPCa lesion contour", r"אותו חתך + קו מתאר של מומחה (csPCa)"),
    (r"Sagittal \(x=(\d+)\); dashed = axial z=(\d+)", r"סגיטלי, x=\1; מקווקו = חתך צירי z=\2"),
    # scan labels
    (r"CT-0  \(no COVID-19 findings\)", r"CT-0: ללא ממצאי COVID-19"),
    (r"CT-1  \(<25% lung involvement\)", r"CT-1: מעורבות ריאתית של פחות מ-25%"),
    (r"CT-2  \(25-50% involvement\)", r"CT-2: מעורבות ריאתית של 25–50%"),
    (r"CT-3  \(50-75% involvement\)", r"CT-3: מעורבות ריאתית של 50–75%"),
    (r"POSITIVE: PDAC", r"חיובי: PDAC"),
    (r"NEGATIVE: non-PDAC", r"שלילי: ללא PDAC"),
    (r"POSITIVE: fracture", r"חיובי: שבר"),
    (r"NEGATIVE: no fracture", r"שלילי: ללא שבר"),
    (r"POSITIVE: PE present", r"חיובי: יש תסחיף ריאתי (PE)"),
    (r"NEGATIVE: no PE", r"שלילי: ללא PE"),
    (r"POSITIVE: csPCa, ISUP (\d)", r"חיובי: csPCa, ISUP \1"),
    (r"NEGATIVE: no csPCa, ISUP (\d)", r"שלילי: ללא csPCa, ISUP \1"),
    # notes
    (r"tumour volume ≈ ([\d.]+) mL \(manual_labels\)", r"נפח הגידול ≈ \1 mL (מסיכה ידנית)"),
    (r"slices centred on the auto-segmented pancreas", r"החתכים ממורכזים על הלבלב (סגמנטציה אוטומטית)"),
    (r"fractured: (.+)", r"חוליות שבורות: \1"),
    (r"no fracture C1-C7", r"אין שבר ב-C1–C7"),
    (r"no clot location given \(study-level label\)", r"מיקום הקריש לא סומן (תווית ברמת הבדיקה)"),
    (r"PSA (\S+), prostate vol (.+), (\w+)", r"PSA \1, נפח ערמונית \2, מרכז \3"),
]


def tr(s: str) -> str:
    for pat, rep in RULES:
        if re.fullmatch(pat, s):
            return re.sub(pat, rep, s).replace("n/a", "לא ידוע")
    raise KeyError(f"no Hebrew translation for: {s!r}")


SUBTITLES = {
    ("MosMedData", "A"): "דרגות חומרה CT-0 (תקין) ו-CT-1 (קל)",
    ("MosMedData", "B"): "דרגות חומרה CT-2 (בינוני) ו-CT-3 (חמור)",
    ("PANORAMA", "A"): "אדנוקרצינומה של צינורות הלבלב (PDAC): סריקות שליליות",
    ("PANORAMA", "B"): "סריקות חיוביות ל-PDAC: חתך נקי מול קו המתאר של הנגע",
    ("RSNA_CSF", "A"): "זיהוי שברים בעמוד השדרה הצווארי: סריקות שליליות",
    ("RSNA_CSF", "B"): "סריקות חיוביות: חתך צירי בגובה התיבה המסומנת,\nוחתך סגיטלי אמצעי",
    ("RSNA_PED", "A"): "תסחיף ריאתי (PE): סריקות שליליות",
    ("RSNA_PED", "B"): "סריקות חיוביות ל-PE (תווית ברמת הבדיקה;\nהקריש עשוי להופיע בחתכים אחרים)",
    ("PI-CAI", "A"): "סרטן ערמונית משמעותי קלינית (csPCa):\nסריקות שליליות (ISUP 0)",
    ("PI-CAI", "B"): "סריקות חיוביות ל-csPCa, לפי דרגת ISUP",
}

WIN_HE = {
    "MosMedData": "חלון ריאות HU [-1350, 150] (W 1500 / L -600)",
    "PANORAMA": "חלון רקמה רכה בטני HU [-150, 250] (W 400 / L 50)",
    "RSNA_CSF": "חלון עצם HU [-500, 1300] (W 1800 / L 400)",
    "RSNA_PED": "חלון כלי דם (PE) HU [-250, 450] (W 700 / L 100)",
    "PI-CAI": "MRI: מתיחת ניגודיות לפי אחוזונים 1–99 בכל סריקה (אין HU)",
}


def fmt(n) -> str:
    return f"{int(n):,}"


def eng(header: str) -> dict[str, str]:
    """English header lines 'Key   : value' -> {key: value} (continuation lines appended)."""
    d, last = {}, None
    for line in header.split("\n"):
        if re.match(r"^\S.*?\s*: ", line):
            k, v = re.split(r"\s*: ", line, maxsplit=1)
            d[k.strip()], last = v.strip(), k.strip()
        elif last:
            d[last] += "\n" + line.strip()
    return d


def grab(pat: str, s: str):
    m = re.search(pat, s)
    if not m:
        raise ValueError(f"pattern {pat!r} not found in {s!r}")
    return m.groups()


def typical_he(scans) -> list[tuple[str, str]]:
    shp = np.median(np.array([s.shape for s in scans]), 0).astype(int)
    spc = np.median(np.array([s.spacing for s in scans]), 0)
    zs = [s.shape[2] for s in scans]
    return [("ממדים טיפוסיים (X, Y, Z)", f"~({shp[0]}, {shp[1]}, {shp[2]}); Z בין {min(zs)} ל-{max(zs)} בדוגמאות"),
            ("ריווח טיפוסי", f"~({spc[0]:.2f}, {spc[1]:.2f}, {spc[2]:.2f}) mm (חציון {len(scans)} הסריקות המוצגות)")]


def header_he(ds: str, en: dict[str, str], scans) -> list[tuple[str, str]]:
    tb = en["Total scans n"]
    cb = en["Class balance"]
    if ds == "MosMedData":
        (n,) = grab(r"^(\d+)", tb)
        cls = cb.split("\n")[0]
        neg, pos = grab(r"binary: (\d+) negative / (\d+) positive", cb)
        rows = [("מודאליות / אזור", "CT חזה (ריאות): חומרת COVID-19 (מוסקבה, 2020)"),
                ("מספר סריקות", f"{fmt(n)} (במבחן הבינארי: CT-0 מול CT-1..4)"),
                ("התפלגות דרגות", cls),
                ("חלוקה בינארית", f"{fmt(neg)} שליליות / {fmt(pos)} חיוביות")]
    elif ds == "PANORAMA":
        (n,) = grab(r"^(\d+)", tb)
        neg, pos, pct = grab(r"non-PDAC (\d+) / PDAC (\d+) \(([\d.]+)% positive\)", cb)
        rows = [("מודאליות / אזור", "CT בטן עם חומר ניגוד (פאזה ורידית-פורטלית): לבלב"),
                ("מספר סריקות", f"{fmt(n)} בדיקות (clinical_information.xlsx)"),
                ("התפלגות מחלקות", f"ללא PDAC {fmt(neg)} / PDAC {fmt(pos)} ({pct}% חיוביות)")]
    elif ds == "RSNA_CSF":
        (n,) = grab(r"^(\d+)", tb)
        neg, pos, pct = grab(r"no fracture (\d+) / fracture (\d+) \(([\d.]+)% positive\)", cb)
        (nbox,) = grab(r"\((\d+) studies have boxes\)", en["Overlay"])
        rows = [("מודאליות / אזור", "CT ללא חומר ניגוד: עמוד שדרה צווארי"),
                ("מספר סריקות", f"{fmt(n)} בדיקות (train.csv)"),
                ("התפלגות מחלקות", f"ללא שבר {fmt(neg)} / שבר {fmt(pos)} ({pct}% חיוביות)"),
                ("שברים לפי חוליה", en["Per vertebra (+)"])]
    elif ds == "RSNA_PED":
        n, ind, used = grab(r"^(\d+) studies; (\d+) indeterminate excluded -> (\d+) used", tb)
        neg, pos, pct = grab(r"no PE (\d+) / PE (\d+) \(([\d.]+)% positive\)", cb)
        rows = [("מודאליות / אזור", "CT אנגיוגרפיה של עורקי הריאה (CTPA): חזה"),
                ("מספר סריקות", f"{fmt(n)} בדיקות; {ind} \"לא חד-משמעיות\" הוצאו, {fmt(used)} בשימוש"),
                ("התפלגות מחלקות", f"ללא PE {fmt(neg)} / PE {fmt(pos)} ({pct}% חיוביות)")]
    elif ds == "PI-CAI":
        (n,) = grab(r"^(\d+)", tb)
        neg, pos, pct = grab(r"no csPCa (\d+) / csPCa (\d+) \(([\d.]+)% pos\)", cb)
        rows = [("מודאליות / אזור", "MRI ביפרמטרי של הערמונית; מוצג ומשמש רצף T2W צירי"),
                ("מספר סריקות", f"{fmt(n)} בדיקות (marksheet.csv)"),
                ("התפלגות מחלקות", f"ללא csPCa {fmt(neg)} / csPCa {fmt(pos)} ({pct}% חיוביות)"),
                ("דרגות ISUP", en["ISUP grades"])]
    else:
        raise KeyError(ds)
    rows += typical_he(scans) + [("חלון תצוגה", WIN_HE[ds])]
    if ds == "PANORAMA":
        rows.append(("שכבת סימון", "אדום = מסיכה ידנית של נגע PDAC (תווית 1)"))
    elif ds == "RSNA_CSF":
        rows.append(("שכבת סימון", f"תיבה אדומה = train_bounding_boxes.csv (ל-{fmt(nbox)} בדיקות יש תיבות)"))
    elif ds == "RSNA_PED":
        rows.append(("הערה", "קרישים נראים כפגמי מילוי כהים בתוך עורקים בהירים"))
    elif ds == "PI-CAI":
        rows.append(("שכבת סימון", "אדום = מסיכת נגע csPCa שסימן מומחה"))
    return rows


# ------------------------------------------------------------------------------------------- layout
def header_box(fig, rows, right=0.585, top=0.975, fs=8.6, gap=0.012):
    """Two right-aligned columns (key | value) inside a rounded box; key column on the right."""
    keys = "\n".join(k + ":" for k, _ in rows)
    vals = "\n".join(v for _, v in rows)
    kt = T(fig, right, top, keys, ha="right", va="top", fontsize=fs, weight="bold", color=INK,
           multialignment="right", linespacing=1.45)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    kb = kt.get_window_extent(r).transformed(fig.transFigure.inverted())
    vt = T(fig, kb.x0 - gap, top, vals, ha="right", va="top", fontsize=fs, color=INK,
           multialignment="right", linespacing=1.45)
    vb = vt.get_window_extent(r).transformed(fig.transFigure.inverted())
    x0, y0 = min(kb.x0, vb.x0) - 0.008, min(kb.y0, vb.y0) - 0.008
    fig.patches.append(FancyBboxPatch((x0, y0), right + 0.008 - x0, top + 0.008 - y0, transform=fig.transFigure,
                                      boxstyle="round,pad=0.004", fc="#f2f5f9", ec="#9aa7b8", zorder=-1))
    return x0, y0


def render_page(pdf, fname, ds, rows, sub, scans, wins, crop_thr):
    fig = plt.figure(figsize=(16, 9), facecolor="white")
    fig.text(0.985, 0.965, ds, ha="right", va="top", fontsize=20, weight="bold", color=INK)
    T(fig, 0.985, 0.905, sub, ha="right", va="top", fontsize=11, color=GREY, multialignment="right", linespacing=1.4)
    _, box_bottom = header_box(fig, rows)
    top, bottom = min(0.80, box_bottom - 0.012), 0.02
    row_h = (top - bottom) / len(scans)
    for r, s in enumerate(scans):
        y1 = top - r * row_h
        color = GREEN if s.label.startswith(("NEG", "CT-0")) else RED  # same rule as the English PDF
        info = (f"{tr(s.label)}   |   מזהה: {s.sid}   |   ממדים (X, Y, Z) = {s.shape}   |   "
                f"ריווח = ({s.spacing[0]:.2f}, {s.spacing[1]:.2f}, {s.spacing[2]:.2f}) mm"
                + (f"   |   {tr(s.note)}" if s.note else ""))
        T(fig, 0.985, y1 - 0.004, info, ha="right", va="top", fontsize=10, weight="bold", color=color)
        n = len(s.panels)
        pw = 0.97 / max(n, 4)
        x_right = 0.985 - (0.97 - pw * n) / 2
        for c, p in enumerate(s.panels):  # RTL: first panel on the right
            ax = fig.add_axes([x_right - (c + 1) * pw + 0.004, y1 - row_h + 0.01, pw - 0.008, row_h - 0.06])
            q = g.Panel(**{**p.__dict__, "title": he(tr(p.title))})
            g.draw(ax, q, wins[s.sid], crop_thr)
            ax.title.set_fontsize(8.6)
    fig.savefig(PAGES / fname, dpi=DPI)
    pdf.savefig(fig)
    plt.close(fig)
    print(f"  page -> {PAGES / fname}", flush=True)


COVER_COLS = ["דאטהסט", "מודאליות / אזור", "משימה", "מספר סריקות", "חלון תצוגה"]
COVER_ROWS = [
    ("MosMedData", "CT חזה", "חומרת COVID-19, דרגות CT-0 עד CT-4", "1,110", "ריאות HU [-1350, 150]"),
    ("PANORAMA", "CT בטן (עם חומר ניגוד)", "PDAC מול ללא PDAC", "2,238", "רקמה רכה HU [-150, 250]"),
    ("RSNA_CSF", "CT עמוד שדרה צווארי", "שבר כלשהו; ריבוי תוויות C1–C7", "2,019", "עצם HU [-500, 1300]"),
    ("RSNA_PED", "CT אנגיוגרפיה ריאתית (CTPA)", "תסחיף ריאתי: יש / אין", "7,279 (7,122 בשימוש)", "כלי דם HU [-250, 450]"),
    ("PI-CAI", "MRI ערמונית (T2W)", "csPCa כן / לא; ISUP 0–5", "1,500", "אחוזונים 1–99 (ללא HU)"),
]
COVER_NOTES = [
    "איך לקרוא את העמודים:",
    "• לכל דאטהסט יש שני עמודים: קודם סריקות שליליות, ואחריהן סריקות חיוביות.",
    "• כל שורה היא סריקה אחת, עם המזהה, התווית, ממדי הנפח המקוריים (X, Y, Z) וריווח הווקסלים.",
    "• כל הנפחים מכוונים ל-LPS ומוצגים במוסכמה רדיולוגית: צד ימין של המטופל מופיע בצד שמאל של התמונה.",
    "• התמונות מצוירות ביחידות mm, כך שחתכים עבים שומרים על הפרופורציות האמיתיות שלהם.",
    "• קווי מתאר ותיבות באדום = סימוני מומחים (כשקיימים); קו צהוב מקווקו = הגובה של החתך הצירי.",
]


def cover(pdf):
    fig = plt.figure(figsize=(16, 9), facecolor="white")
    T(fig, 0.95, 0.90, "מדריך חזותי לדאטהסטים", ha="right", va="top", fontsize=34, weight="bold", color=INK)
    T(fig, 0.95, 0.80, "חמישה דאטהסטים של הדמיה רפואית תלת-ממדית, ששימשו להשוואת SPECTRE, CT-FM ו-TAP-CT",
      ha="right", va="top", fontsize=15, color=GREY)
    widths = [0.13, 0.20, 0.24, 0.15, 0.18]               # right-to-left column order
    edges = np.cumsum([0.0] + widths)
    right, top, rh = 0.95, 0.70, 0.068
    ax = fig.add_axes([0, 0, 1, 1], facecolor="none")
    ax.set_xlim(0, 1), ax.set_ylim(0, 1), ax.axis("off")
    for r, row in enumerate([COVER_COLS] + [list(x) for x in COVER_ROWS]):
        y = top - r * rh
        ax.add_patch(plt.Rectangle((right - edges[-1], y - rh), edges[-1], rh, fc="#e3e9f1" if r == 0 else
                                   ("#ffffff" if r % 2 else "#f7f9fc"), ec="#c8d0db", lw=0.8))
        for c, cell in enumerate(row):
            T(ax, right - edges[c] - 0.008, y - rh / 2, cell, ha="right", va="center", fontsize=13,
              weight="bold" if r == 0 or c == 0 else "normal", color=INK)
        for e in edges[1:-1]:
            ax.plot([right - e] * 2, [y - rh, y], color="#c8d0db", lw=0.8)
    y = top - 6 * rh - 0.045
    for i, line in enumerate(COVER_NOTES):
        T(fig, right, y - i * 0.034, line, ha="right", va="top", fontsize=12 if i else 13,
          weight="bold" if i == 0 else "normal", color="#333")
    fig.savefig(PAGES / "00_cover.png", dpi=DPI)
    pdf.savefig(fig)
    plt.close(fig)
    print(f"  page -> {PAGES / '00_cover.png'}", flush=True)


# --------------------------------------------------------------------------------------------- main
def collect():
    """Run the English gallery's loaders (same seed => same scans); keep only picklable data."""
    data = []
    for fn in (g.mosmed, g.panorama, g.rsna_csf, g.rsna_ped, g.picai):
        pages, win_fn, crop_thr = fn()
        for ab, (ds, header, scans, sub) in zip("AB", pages):
            data.append(dict(ds=ds, ab=ab, header=header(), scans=scans, crop_thr=crop_thr,
                             wins={s.sid: win_fn(s) for s in scans}))
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=None, help="pickle of loaded slices (speeds up re-layout)")
    args = ap.parse_args()
    t0 = time.time()
    PAGES.mkdir(parents=True, exist_ok=True)
    if args.cache and args.cache.exists():
        data = pickle.loads(args.cache.read_bytes())
        print(f"[cache] loaded {args.cache}")
    else:
        data = collect()
        if args.cache:
            args.cache.write_bytes(pickle.dumps(data))
    all_scans = {}
    for d in data:
        all_scans.setdefault(d["ds"], []).extend(d["scans"])
    pdf_path = OUT / "DATASETS_VISUAL_GUIDE_HE.pdf"
    with PdfPages(pdf_path) as pdf:
        cover(pdf)
        for page, d in enumerate(data, 1):
            rows = header_he(d["ds"], eng(d["header"]), all_scans[d["ds"]])
            render_page(pdf, f"{page:02d}_{d['ds']}_{d['ab']}.png", d["ds"], rows, SUBTITLES[(d["ds"], d["ab"])],
                        d["scans"], d["wins"], d["crop_thr"])
        pdf.infodict()["Title"] = "Datasets Visual Guide (Hebrew)"
    print(f"\nPDF: {pdf_path}  ({pdf_path.stat().st_size / 1e6:.2f} MB)  total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
