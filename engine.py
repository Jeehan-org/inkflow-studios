import io
import json
import math
import random
import re
import cv2
import numpy as np
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import ImageReader
from scanner import deskew_sheet_bytes

FILL_EVEN_ODD = getattr(canvas, "FILL_EVEN_ODD", 0)

SHARP_SYMBOLS = set("<>≤≥→←↔⇒↑↓^√ΔΣ[]×≠±=#|\\")

HANDDRAWN_SYMBOLS = {
    "&": {
        "width": 0.68,
        "strokes": [
            [
                (0.62, 0.42), (0.47, 0.14), (0.24, 0.03), (0.06, 0.20),
                (0.12, 0.41), (0.34, 0.57), (0.42, 0.78), (0.28, 0.93),
                (0.15, 0.78), (0.24, 0.52), (0.43, 0.24), (0.64, 0.04),
            ]
        ],
    },
    "@": {
        "width": 0.86,
        "strokes": [
            [
                (0.57, 0.46), (0.50, 0.58), (0.35, 0.55), (0.28, 0.36),
                (0.36, 0.22), (0.52, 0.28), (0.58, 0.50), (0.54, 0.22),
                (0.68, 0.22), (0.80, 0.40), (0.76, 0.68), (0.54, 0.84),
                (0.24, 0.80), (0.07, 0.54), (0.12, 0.20), (0.36, 0.04),
                (0.68, 0.06),
            ]
        ],
    },
    "[": {"width": 0.38, "strokes": [[(0.30, 0.96), (0.10, 0.95), (0.10, -0.05), (0.31, -0.06)]]},
    "]": {"width": 0.38, "strokes": [[(0.08, 0.96), (0.28, 0.95), (0.28, -0.05), (0.07, -0.06)]]},
    "{": {
        "width": 0.44,
        "strokes": [[(0.35, 0.96), (0.21, 0.92), (0.19, 0.64), (0.08, 0.46), (0.19, 0.28), (0.21, 0.00), (0.36, -0.05)]],
    },
    "}": {
        "width": 0.44,
        "strokes": [[(0.09, 0.96), (0.23, 0.92), (0.25, 0.64), (0.36, 0.46), (0.25, 0.28), (0.23, 0.00), (0.08, -0.05)]],
    },
    "<": {"width": 0.58, "strokes": [[(0.50, 0.74), (0.08, 0.44), (0.50, 0.14)]]},
    ">": {"width": 0.58, "strokes": [[(0.08, 0.74), (0.50, 0.44), (0.08, 0.14)]]},
    "^": {"width": 0.48, "strokes": [[(0.06, 0.62), (0.24, 0.94), (0.43, 0.62)]]},
    "~": {"width": 0.62, "strokes": [[(0.04, 0.40), (0.18, 0.54), (0.32, 0.42), (0.46, 0.30), (0.58, 0.44)]]},
    "_": {"width": 0.60, "strokes": [[(0.02, -0.06), (0.30, -0.05), (0.58, -0.06)]]},
    "*": {
        "width": 0.46,
        "strokes": [[(0.23, 0.90), (0.23, 0.48)], [(0.05, 0.78), (0.41, 0.58)], [(0.05, 0.58), (0.41, 0.78)]],
    },
    "=": {"width": 0.58, "strokes": [[(0.06, 0.32), (0.52, 0.33)], [(0.06, 0.58), (0.52, 0.59)]]},
    "%": {
        "width": 0.74,
        "strokes": [
            [(0.12, 0.04), (0.37, 0.45), (0.62, 0.88)],
            [(0.19, 0.86), (0.09, 0.76), (0.19, 0.66), (0.29, 0.76), (0.19, 0.86)],
            [(0.55, 0.28), (0.45, 0.18), (0.55, 0.08), (0.65, 0.18), (0.55, 0.28)],
        ],
    },
    "#": {
        "width": 0.68,
        "strokes": [[(0.24, 0.04), (0.30, 0.88)], [(0.46, 0.04), (0.52, 0.88)], [(0.08, 0.60), (0.66, 0.61)], [(0.05, 0.32), (0.63, 0.33)]],
    },
    "\\": {"width": 0.44, "strokes": [[(0.06, 0.94), (0.38, -0.02)]]},
    "|": {"width": 0.36, "strokes": [[(0.18, 1.08), (0.18, -0.18)]]},
    "$": {
        "width": 0.58,
        "strokes": [
            [(0.50, 0.80), (0.30, 0.88), (0.10, 0.74), (0.18, 0.54), (0.46, 0.42), (0.48, 0.18), (0.26, 0.08), (0.08, 0.20)],
            [(0.29, 1.02), (0.29, -0.08)],
        ],
    },
    "₹": {
        "width": 0.66,
        "strokes": [
            [(0.04, 0.88), (0.35, 0.89), (0.62, 0.88)],
            [(0.04, 0.64), (0.34, 0.65), (0.58, 0.64)],
            [(0.24, 0.88), (0.43, 0.74), (0.40, 0.50), (0.20, 0.39), (0.08, 0.41), (0.33, 0.17), (0.54, 0.02)],
        ],
    },
    "€": {
        "width": 0.62,
        "strokes": [
            [(0.56, 0.78), (0.38, 0.90), (0.16, 0.74), (0.12, 0.44), (0.18, 0.14), (0.40, 0.04), (0.56, 0.16)],
            [(0.04, 0.56), (0.44, 0.57)],
            [(0.04, 0.36), (0.42, 0.37)],
        ],
    },
    "£": {
        "width": 0.58,
        "strokes": [
            [(0.50, 0.78), (0.38, 0.92), (0.20, 0.80), (0.22, 0.46), (0.14, 0.14), (0.06, 0.06), (0.30, 0.08), (0.54, 0.06)],
            [(0.06, 0.48), (0.42, 0.49)],
        ],
    },
    "→": {"width": 0.96, "strokes": [[(0.06, 0.44), (0.88, 0.44)], [(0.62, 0.66), (0.88, 0.44), (0.62, 0.22)]]},
    "←": {"width": 0.96, "strokes": [[(0.88, 0.44), (0.06, 0.44)], [(0.32, 0.66), (0.06, 0.44), (0.32, 0.22)]]},
    "↔": {
        "width": 1.02,
        "strokes": [[(0.08, 0.44), (0.94, 0.44)], [(0.30, 0.62), (0.08, 0.44), (0.30, 0.26)], [(0.72, 0.62), (0.94, 0.44), (0.72, 0.26)]],
    },
    "⇒": {
        "width": 0.96,
        "strokes": [[(0.06, 0.54), (0.76, 0.54)], [(0.06, 0.34), (0.76, 0.34)], [(0.62, 0.68), (0.88, 0.44), (0.62, 0.20)]],
    },
    "↑": {"width": 0.52, "strokes": [[(0.26, 0.04), (0.26, 0.90)], [(0.06, 0.64), (0.26, 0.90), (0.46, 0.64)]]},
    "↓": {"width": 0.52, "strokes": [[(0.26, 0.90), (0.26, 0.04)], [(0.06, 0.30), (0.26, 0.04), (0.46, 0.30)]]},
    "≤": {"width": 0.64, "strokes": [[(0.54, 0.88), (0.10, 0.60), (0.54, 0.32)], [(0.10, 0.12), (0.54, 0.12)]]},
    "≥": {"width": 0.64, "strokes": [[(0.10, 0.88), (0.54, 0.60), (0.10, 0.32)], [(0.10, 0.12), (0.54, 0.12)]]},
    "≈": {
        "width": 0.68,
        "strokes": [
            [(0.05, 0.56), (0.20, 0.69), (0.36, 0.55), (0.50, 0.47), (0.63, 0.60)],
            [(0.05, 0.30), (0.20, 0.43), (0.36, 0.29), (0.50, 0.21), (0.63, 0.34)],
        ],
    },
    "≠": {"width": 0.64, "strokes": [[(0.07, 0.60), (0.57, 0.61)], [(0.07, 0.34), (0.57, 0.35)], [(0.17, 0.10), (0.49, 0.84)]]},
    "±": {"width": 0.60, "strokes": [[(0.30, 0.88), (0.30, 0.38)], [(0.08, 0.63), (0.52, 0.64)], [(0.08, 0.18), (0.52, 0.19)]]},
    "÷": {
        "width": 0.60,
        "strokes": [
            [(0.08, 0.46), (0.52, 0.47)],
            [(0.30, 0.74), (0.26, 0.70), (0.30, 0.66), (0.34, 0.70), (0.30, 0.74)],
            [(0.30, 0.24), (0.26, 0.20), (0.30, 0.16), (0.34, 0.20), (0.30, 0.24)],
        ],
    },
    "×": {"width": 0.52, "strokes": [[(0.09, 0.68), (0.43, 0.20)], [(0.43, 0.68), (0.09, 0.20)]]},
    "°": {"width": 0.34, "strokes": [[(0.17, 0.90), (0.07, 0.80), (0.17, 0.70), (0.27, 0.80), (0.17, 0.90)]]},
    "√": {"width": 0.66, "strokes": [[(0.04, 0.42), (0.16, 0.38), (0.26, 0.04), (0.46, 0.90), (0.64, 0.90)]]},
    "∞": {
        "width": 0.88,
        "strokes": [
            [
                (0.44, 0.42), (0.28, 0.59), (0.10, 0.53), (0.10, 0.31),
                (0.28, 0.25), (0.44, 0.42), (0.60, 0.59), (0.78, 0.53),
                (0.78, 0.31), (0.60, 0.25), (0.44, 0.42),
            ]
        ],
    },
    "∝": {
        "width": 0.76,
        "strokes": [[(0.70, 0.60), (0.52, 0.42), (0.32, 0.24), (0.10, 0.30), (0.10, 0.54), (0.32, 0.60), (0.52, 0.42), (0.70, 0.24)]],
    },
    "π": {
        "width": 0.64,
        "strokes": [[(0.04, 0.56), (0.33, 0.58), (0.60, 0.60)], [(0.21, 0.56), (0.19, 0.28), (0.15, 0.04)], [(0.45, 0.57), (0.43, 0.22), (0.47, 0.04), (0.56, 0.08)]],
    },
    "θ": {
        "width": 0.52,
        "strokes": [[(0.28, 0.90), (0.10, 0.66), (0.08, 0.26), (0.24, 0.04), (0.42, 0.28), (0.44, 0.68), (0.28, 0.90)], [(0.10, 0.46), (0.43, 0.47)]],
    },
    "α": {
        "width": 0.62,
        "strokes": [[(0.54, 0.56), (0.40, 0.20), (0.22, 0.04), (0.08, 0.18), (0.10, 0.44), (0.26, 0.56), (0.44, 0.36), (0.52, 0.08), (0.58, 0.06)]],
    },
    "β": {
        "width": 0.56,
        "strokes": [[(0.12, -0.14), (0.16, 0.46), (0.22, 0.86), (0.40, 0.92), (0.46, 0.72), (0.24, 0.52), (0.48, 0.36), (0.46, 0.12), (0.22, 0.06)]],
    },
    "λ": {
        "width": 0.58,
        "strokes": [[(0.12, 0.86), (0.26, 0.86), (0.50, 0.04)], [(0.34, 0.52), (0.10, 0.04)]],
    },
    "μ": {
        "width": 0.58,
        "strokes": [[(0.12, -0.18), (0.14, 0.58)], [(0.14, 0.18), (0.28, 0.04), (0.44, 0.14), (0.46, 0.58)], [(0.46, 0.14), (0.54, 0.04)]],
    },
    "Δ": {"width": 0.68, "strokes": [[(0.34, 0.92), (0.06, 0.04), (0.62, 0.05), (0.34, 0.92)]]},
    "Σ": {"width": 0.60, "strokes": [[(0.54, 0.90), (0.08, 0.90), (0.36, 0.48), (0.06, 0.04), (0.56, 0.05)]]},
    "Ω": {
        "width": 0.68,
        "strokes": [[(0.06, 0.06), (0.22, 0.06), (0.12, 0.44), (0.18, 0.78), (0.34, 0.90), (0.50, 0.78), (0.56, 0.44), (0.46, 0.06), (0.62, 0.06)]],
    },
    "•": {"width": 0.30, "strokes": [[(0.15, 0.44), (0.10, 0.38), (0.15, 0.32), (0.20, 0.38), (0.15, 0.44)]]},
}

SUPERSCRIPT_DIGITS = {
    "⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4",
    "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9",
}

FLUID_BIGRAMS = {
    "th", "he", "in", "er", "an", "re", "on", "at", "en", "nd",
    "ti", "es", "or", "te", "of", "ed", "is", "it", "al", "ar",
    "st", "to", "nt", "ng", "se", "ha", "ou", "io", "le", "ve",
    "co", "me", "de", "hi", "ri", "ro", "ic", "ne", "ea", "ra",
    "ce", "ch", "sh", "qu", "wh", "tr", "pr", "gr",
}

SHORT_CONNECTORS = {"a", "an", "of", "to", "in", "on", "at", "by", "is", "as", "or", "the", "and"}
OPEN_BRACKETS = set("([{")
CLOSE_BRACKETS = set(")]}")
MATH_OPS = set("=+-<>≤≥≠±÷×→←↔⇒↑↓≈∝")
NARROW_STEMS = set("il1|!t")


def hex_to_rgb(hex_color):
    hex_color = hex_color.lstrip("#")
    return tuple(int(hex_color[i : i + 2], 16) / 255.0 for i in (0, 2, 4))


def normalize_pasted_text(text):
    """Normalizes smart quotes, arrows, and missing sentence spaces while preserving filenames."""
    replacements = {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2026": "...",
        "\u00a0": " ",
        "\t": "    ",
        "->": "→",
        "<-": "←",
    }
    for bad, good in replacements.items():
        text = text.replace(bad, good)

    text = re.sub(r"([.!?])([A-Z(])", r"\1 \2", text)
    text = re.sub(r"(\)\.)([A-Z(])", r"\1 \2", text)
    return text


def _warp_point(x, y, glyph_w, warp):
    """Smooth continuous organic morphing so repeated letters never look like identical clones."""
    bend_x, taper_x, arch_y, wave_y = warp
    nx = (x / max(glyph_w, 0.25)) - 0.5
    ny = y - 0.45
    wx = x + bend_x * (ny * ny) + taper_x * (nx * ny)
    wy = y + arch_y * nx + wave_y * math.sin(nx * math.pi)
    return wx, wy


def _add_smooth_bspline_contour(path, poly, scale, glyph_w, warp):
    """Convex-hull-bounded quadratic-to-cubic B-spline: 100% silky smooth, impossible to kink or overshoot."""
    n = len(poly)
    if n < 3:
        return

    pts = []
    for p in poly:
        wx, wy = _warp_point(p[0], p[1], glyph_w, warp)
        pts.append((wx * scale, wy * scale))

    mids = [
        (0.5 * (pts[i][0] + pts[(i + 1) % n][0]), 0.5 * (pts[i][1] + pts[(i + 1) % n][1]))
        for i in range(n)
    ]

    path.moveTo(mids[-1][0], mids[-1][1])
    for i in range(n):
        a = mids[i - 1]
        q = pts[i]
        b = mids[i]
        cp1x = a[0] + (2.0 / 3.0) * (q[0] - a[0])
        cp1y = a[1] + (2.0 / 3.0) * (q[1] - a[1])
        cp2x = b[0] + (2.0 / 3.0) * (q[0] - b[0])
        cp2y = b[1] + (2.0 / 3.0) * (q[1] - b[1])
        path.curveTo(cp1x, cp1y, cp2x, cp2y, b[0], b[1])

    path.close()


def _sample_bspline_points(poly, scale, glyph_w, warp):
    """Evaluates smooth B-spline contour vertices for crisp anti-aliased live preview."""
    n = len(poly)
    if n < 3:
        return []
    pts = [(_warp_point(p[0], p[1], glyph_w, warp)) for p in poly]
    pts = [(x * scale, y * scale) for x, y in pts]
    mids = [
        (0.5 * (pts[i][0] + pts[(i + 1) % n][0]), 0.5 * (pts[i][1] + pts[(i + 1) % n][1]))
        for i in range(n)
    ]
    out = []
    for i in range(n):
        a = mids[i - 1]
        q = pts[i]
        b = mids[i]
        out.append(a)
        out.append((0.25 * a[0] + 0.5 * q[0] + 0.25 * b[0], 0.25 * a[1] + 0.5 * q[1] + 0.25 * b[1]))
    return out


def _draw_open_strokes_pdf(
    c, strokes, gw, scale, stroke_w_norm, natural_slant, warp, r, g, b, alpha, rng, lw_mult=1.34, sharp=False
):
    """Draws hand-drawn vector strokes matched to your real ballpoint pen thickness & slant."""
    slant_shear = math.tan(math.radians(natural_slant))
    pen_lw = max(0.95, scale * stroke_w_norm * lw_mult)

    c.setStrokeColorRGB(r, g, b)
    c.setStrokeAlpha(alpha)
    c.setLineWidth(pen_lw)
    c.setLineCap(1)
    c.setLineJoin(1)

    eff_warp = tuple(v * 0.20 for v in warp) if sharp else warp

    path = c.beginPath()
    for stroke in strokes:
        pts = []
        for x, y in stroke:
            sx = x + slant_shear * (y - 0.45) + rng.uniform(-0.004, 0.004)
            sy = y + rng.uniform(-0.004, 0.004)
            wx, wy = _warp_point(sx, sy, gw, eff_warp)
            pts.append((wx * scale, wy * scale))

        if len(pts) < 2:
            continue
        path.moveTo(pts[0][0], pts[0][1])

        if sharp or len(pts) == 2:
            for i in range(len(pts) - 1):
                p1, p2 = pts[i], pts[i + 1]
                mx = 0.5 * (p1[0] + p2[0]) + rng.uniform(-0.006, 0.006) * scale
                my = 0.5 * (p1[1] + p2[1]) + rng.uniform(-0.006, 0.006) * scale
                path.curveTo(mx, my, mx, my, p2[0], p2[1])
        else:
            for i in range(len(pts) - 1):
                p1 = pts[i]
                p2 = pts[i + 1]
                mx = 0.5 * (p1[0] + p2[0])
                my = 0.5 * (p1[1] + p2[1])
                path.curveTo(p1[0], p1[1], mx, my, p2[0], p2[1])

    c.drawPath(path, stroke=1, fill=0)


def _compute_optical_kern(prev_data, curr_data, target_gap):
    """Uses 5-band ink-edge profiles to guarantee zero collisions while keeping flow naturally tight."""
    if not prev_data or not curr_data:
        return target_gap
    rp = prev_data.get("right_p")
    lp = curr_data.get("left_p")
    if not rp or not lp or len(rp) != len(lp):
        return target_gap

    prev_w = max(prev_data.get("width", 0.2), 0.16)
    min_clearance = None
    for r_edge, l_edge in zip(rp, lp):
        if r_edge is not None and l_edge is not None:
            c_val = (prev_w - r_edge) + l_edge
            if min_clearance is None or c_val < min_clearance:
                min_clearance = c_val

    if min_clearance is None:
        return target_gap

    needed = target_gap - min_clearance
    return max(-0.06, min(0.16, needed))


def _build_composite_plan(ch, glyphs, xh_ratio):
    """Builds pen-matched exponents (10², 2³, x²) and dashes from the user's own glyphs."""
    if glyphs is None:
        return None

    def has(*chars):
        return all(k in glyphs for k in chars)

    def gw(k):
        return max(glyphs[k]["width"], 0.15)

    # Clearly raised pen-matched superscripts so 10² and 2³ never read as 102 or 23
    if ch in SUPERSCRIPT_DIGITS and has(SUPERSCRIPT_DIGITS[ch]):
        d = SUPERSCRIPT_DIGITS[ch]
        w = gw(d) * 0.44 + 0.14
        return {"width": w, "parts": [("glyph", d, 0.08, 0.78, 0.44, 0.44, -2.0, True)]}

    if ch in ("–", "—") and has("-"):
        mw = gw("-")
        stretch = 1.35 if ch == "–" else 1.70
        return {"width": mw * stretch, "parts": [("glyph", "-", 0.0, 0.0, stretch, 1.0, 0.0, False)]}

    return None


def _load_profile(profile_path):
    with open(profile_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _compute_document_layout(
    text,
    profile_data=None,
    font_name=None,
    font_size=13,
    ink_hex="#13225E",
    top_margin_mm=38.0,
    left_margin_mm=28.0,
    right_margin_mm=15.0,
    line_spacing_mm=8.0,
    letter_spacing=1.0,
    realism_level=0.75,
    imperfection_level=1.0,
    line_positions_mm=None,
    seed=42,
):
    """Biomechanical wrist-pivot engine with 0 -> High -> Extreme (0.0–2.0) human imperfection & protected symbols."""
    rng = random.Random(seed)
    text = normalize_pasted_text(text)
    page_w, page_h = A4

    glyphs = profile_data["glyphs"] if profile_data else None
    stroke_w_norm = float(profile_data.get("stroke_width", 0.115)) if profile_data else 0.115
    xh_ratio = float(profile_data.get("x_height_ratio", 0.62)) if profile_data else 0.62
    avg_char_w = float(profile_data.get("avg_char_width", 0.55)) if profile_data else 0.55
    natural_slant = float(profile_data.get("natural_slant", 0.0)) if profile_data else 0.0

    base_r, base_g, base_b = hex_to_rgb(ink_hex)
    glyph_scale = float(font_size)
    sym_w_scale = max(0.85, min(1.22, avg_char_w / 0.55))
    ls = max(0.55, min(1.60, float(letter_spacing)))
    base_target_gap = 0.056 * ls
    post_punct = set(".,;:!?%°⁰¹²³⁴⁵⁶⁷⁸⁹")

    composite_cache = {}
    last_variant_used = {}

    def get_composite(ch):
        if ch not in composite_cache:
            composite_cache[ch] = _build_composite_plan(ch, glyphs, xh_ratio)
        return composite_cache[ch]

    def pick_glyph_data(ch, force_alternate=False):
        if glyphs is None:
            return None
        alt_key = f"{ch}__2"
        if ch in glyphs and alt_key in glyphs:
            prev_choice = last_variant_used.get(ch, 0)
            choice = (1 - prev_choice) if force_alternate else rng.choice([0, 1])
            last_variant_used[ch] = choice
            return glyphs[alt_key] if choice == 1 else glyphs[ch]
        if ch in glyphs:
            return glyphs[ch]
        if ch.lower() in glyphs:
            return glyphs[ch.lower()]
        if ch.upper() in glyphs:
            return glyphs[ch.upper()]
        return None

    def get_char_width(ch, data_override=None):
        if glyphs is not None:
            if ch == " ":
                return glyph_scale * max(0.46, avg_char_w * 0.88) * (0.88 + 0.12 * ls)
            data = (
                data_override
                if data_override is not None
                else glyphs.get(ch) or glyphs.get(ch.lower()) or glyphs.get(ch.upper())
            )
            if data is not None:
                return max(data["width"], 0.17) * glyph_scale
            comp = get_composite(ch)
            if comp is not None:
                return comp["width"] * glyph_scale
            if ch in HANDDRAWN_SYMBOLS:
                return HANDDRAWN_SYMBOLS[ch]["width"] * sym_w_scale * glyph_scale
            return pdfmetrics.stringWidth(ch, "Helvetica-Oblique", font_size * 0.90)
        return pdfmetrics.stringWidth(ch, font_name, font_size)

    def get_word_width(word):
        return sum(get_char_width(ch) + (base_target_gap * glyph_scale) for ch in word)

    x_start = left_margin_mm * mm
    x_max_base = page_w - (right_margin_mm * mm)
    bottom_limit = 18 * mm
    line_step = line_spacing_mm * mm

    use_exact_lines = bool(line_positions_mm)
    line_idx = 0
    pages = [[]]

    def get_line_base_y():
        if use_exact_lines:
            return page_h - (line_positions_mm[line_idx] * mm) + (0.28 * mm)
        return page_h - (top_margin_mm * mm) - (line_idx * line_step)

    def advance_line():
        nonlocal line_idx
        line_idx += 1
        if use_exact_lines:
            if line_idx >= len(line_positions_mm):
                pages.append([])
                line_idx = 0
        else:
            if get_line_base_y() < bottom_limit:
                pages.append([])
                line_idx = 0

    k = max(0.0, min(1.0, float(realism_level)))
    imp = max(0.0, min(2.0, float(imperfection_level)))
    org = 0.35 * k + 0.65 * imp
    margin_drift_mm = 0.4

    ink_alpha_state = 0.92
    ink_press_state = 0.14
    ink_shade_state = 1.0

    def next_margin_drift(prev_drift):
        return max(0.0, min(3.4, 0.45 * prev_drift + rng.uniform(0.0, 2.2) * min(1.5, org)))

    def place_word_tokens(
        word_str,
        x_cur,
        base_y,
        line_slope,
        wrist_state,
        drift_y,
        slant_deg,
        x_max,
        fatigue,
        extra_compress=1.0,
    ):
        nonlocal ink_alpha_state, ink_press_state, ink_shade_state

        word_len = max(1, len(word_str))
        word_slant_target = rng.uniform(-2.8, 3.4) * org + (1.6 * k * fatigue)
        word_arc = rng.uniform(-0.36, 0.36) * org * mm
        word_bounce_y = rng.uniform(-0.28, 0.28) * org * mm
        line_progress = max(0.0, min(1.0, (x_cur - x_start) / max(1.0, x_max - x_start)))
        edge_compress = extra_compress * (1.0 - (0.048 * k * line_progress))
        word_speed_sx = edge_compress * (
            1.0 - (min(word_len, 12) - 4) * 0.006 * k + rng.uniform(-0.052, 0.052) * org
        )
        word_scale_y = 1.0 + rng.uniform(-0.058, 0.058) * org

        word_alpha_target = 0.93 - rng.uniform(0.0, 0.042) * k
        word_press_target = 0.14 + rng.uniform(-0.022, 0.026) * k
        word_shade_target = 1.0 + rng.uniform(-0.032, 0.032) * k

        prev_ch = ""
        prev2_ch = ""
        prev_data = None

        for idx_in_word, ch in enumerate(word_str):
            is_repeat = (ch.lower() == prev_ch.lower()) or (ch.lower() == prev2_ch.lower())
            curr_data = pick_glyph_data(ch, force_alternate=(ch == prev_ch))
            clone_boost = (1.35 + 0.15 * imp) if is_repeat else 1.0
            is_symbol = (not ch.isalnum()) or (ch in SUPERSCRIPT_DIGITS) or (ch in HANDDRAWN_SYMBOLS)

            if idx_in_word > 0:
                pair = (prev_ch + ch).lower()
                if ch in SUPERSCRIPT_DIGITS:
                    target_gap = 0.06
                elif ch == '"' or prev_ch == '"':
                    target_gap = 0.30 if (ch.lower() in NARROW_STEMS or prev_ch.lower() in NARROW_STEMS) else 0.26
                elif prev_ch.lower() == ch.lower() and ch.lower() in NARROW_STEMS:
                    target_gap = 0.135 * ls
                elif pair in ("cl", "rn", "vv"):
                    target_gap = 0.125 * ls
                elif ch in OPEN_BRACKETS or ch in "!?'":
                    target_gap = 0.16 * ls
                elif ch in CLOSE_BRACKETS or ch in MATH_OPS or prev_ch in MATH_OPS:
                    target_gap = 0.14 * ls
                elif pair in FLUID_BIGRAMS:
                    target_gap = base_target_gap * 0.68
                else:
                    target_gap = base_target_gap

                spacing_err = 1.0 + rng.uniform(-0.24, 0.30) * org
                if ch.isalpha() and prev_ch.isalpha() and rng.random() < (0.045 * imp):
                    spacing_err += rng.uniform(0.20, 0.45)

                kern_adj = _compute_optical_kern(prev_data, curr_data, target_gap)
                if ch == '"' or prev_ch == '"':
                    quote_floor = 0.30 if (ch.lower() in NARROW_STEMS or prev_ch.lower() in NARROW_STEMS) else 0.26
                    kern_adj = max(quote_floor, kern_adj)
                    spacing_err = max(1.0, spacing_err)
                elif is_symbol or (not prev_ch.isalnum()):
                    kern_adj = max(0.08 * ls, kern_adj)
                    spacing_err = max(0.95, spacing_err)
                x_cur += kern_adj * glyph_scale * spacing_err

            u = (x_cur - wrist_state["start_x"]) / wrist_state["span_pt"]
            if u >= 1.0:
                wrist_state["start_x"] = x_cur
                wrist_state["span_pt"] = rng.uniform(46.0, 64.0) * mm
                wrist_state["arch_pt"] = rng.uniform(0.24, 0.62) * org * mm * rng.choice([-1.0, 1.0])
                wrist_state["base_y_off"] = 0.42 * wrist_state["base_y_off"] + rng.uniform(-0.34, 0.34) * org * mm
                u = 0.0

            wrist_arc_y = (1.0 - (2.0 * u - 1.0) ** 2) * wrist_state["arch_pt"] + wrist_state["base_y_off"]
            wrist_slant_bias = (u - 0.5) * 3.0 * org

            progress = idx_in_word / float(max(1, word_len - 1)) if word_len > 1 else 0.5
            arc_y = math.sin(progress * math.pi) * word_arc
            drift_y = 0.80 * drift_y + rng.uniform(-0.18, 0.18) * org * mm

            letter_slip_y = (
                0.0
                if is_symbol
                else (rng.uniform(-0.22, 0.22) * imp * mm if (imp > 0.6 and rng.random() < 0.12 * imp) else 0.0)
            )
            line_trend = (x_cur - x_start) * line_slope

            slant_deg = 0.68 * slant_deg + 0.32 * (
                word_slant_target + wrist_slant_bias + rng.uniform(-1.9, 1.9) * org * clone_boost
            )
            rot_mult = 0.25 if is_symbol else 1.0
            micro_rot = rng.uniform(-1.6, 1.6) * org * clone_boost * rot_mult

            start_boost = (0.032 * k) if idx_in_word == 0 else (-0.020 * k * progress)
            if is_symbol:
                sx = max(0.92, min(1.08, word_speed_sx))
                sy = max(0.92, min(1.08, word_scale_y))
            else:
                sx = (word_speed_sx + start_boost) * (1.0 + rng.uniform(-0.062, 0.062) * org * clone_boost)
                sy = (word_scale_y + start_boost * 0.7) * (1.0 + rng.uniform(-0.058, 0.058) * org * clone_boost)
                sx = max(0.78, min(1.24, sx))
                sy = max(0.80, min(1.22, sy))

            y_extra = 0.0
            if ch == '"':
                sx *= 0.72
                sy *= 0.68
                y_extra = 0.24 * glyph_scale

            shear_x = math.tan(math.radians(max(-16.0, min(16.0, slant_deg))))

            w_cap = (0.20 if is_symbol else min(1.65, org))
            warp = (
                rng.uniform(-0.098, 0.098) * w_cap * clone_boost,
                rng.uniform(-0.102, 0.102) * w_cap * clone_boost,
                rng.uniform(-0.058, 0.058) * w_cap * clone_boost,
                rng.uniform(-0.042, 0.042) * w_cap * clone_boost,
            )

            ink_alpha_state = 0.86 * ink_alpha_state + 0.14 * (word_alpha_target - progress * 0.025 * k)
            ink_press_state = 0.86 * ink_press_state + 0.14 * word_press_target
            ink_shade_state = 0.86 * ink_shade_state + 0.14 * word_shade_target

            alpha = max(0.86, min(0.96, ink_alpha_state))
            pen_press = max(0.11, min(0.19, ink_press_state))
            shade = max(0.95, min(1.05, ink_shade_state))

            r = min(1.0, max(0.0, base_r * shade))
            g = min(1.0, max(0.0, base_g * shade))
            b = min(1.0, max(0.0, base_b * shade))

            pages[-1].append(
                (
                    ch,
                    curr_data,
                    x_cur,
                    base_y + wrist_arc_y + word_bounce_y + drift_y + letter_slip_y + line_trend + arc_y + y_extra,
                    micro_rot,
                    sx,
                    sy,
                    shear_x,
                    warp,
                    r,
                    g,
                    b,
                    alpha,
                    pen_press,
                )
            )

            punct_extra = (glyph_scale * 0.06 * ls) if ch in post_punct else 0.0
            x_cur += (get_char_width(ch, data_override=curr_data) * sx) + punct_extra
            prev2_ch = prev_ch
            prev_ch = ch
            prev_data = curr_data

        return x_cur, drift_y, slant_deg

    for para in text.split("\n"):
        if not para.strip():
            advance_line()
            continue

        words = para.split(" ")
        margin_drift_mm = next_margin_drift(margin_drift_mm)
        x_cursor = x_start + margin_drift_mm * mm
        x_max = x_max_base - rng.uniform(0.0, 10.5) * min(1.4, org) * mm
        line_slope = rng.uniform(-0.0032, 0.0032) * org
        drift_y = 0.0
        slant_deg = 0.0
        wrist_state = {
            "start_x": x_cursor,
            "span_pt": rng.uniform(46.0, 64.0) * mm,
            "arch_pt": rng.uniform(0.24, 0.60) * org * mm * rng.choice([-1.0, 1.0]),
            "base_y_off": rng.uniform(-0.24, 0.24) * org * mm,
        }

        for word in words:
            if not word:
                continue

            fatigue = min(1.0, line_idx / 24.0)
            word_w = get_word_width(word)
            extra_compress = 1.0

            overflow = (x_cursor + word_w) - x_max
            if x_cursor > (x_start + 2 * mm) and overflow > 0:
                if overflow < (6.5 * min(1.5, imp) * mm) and word_w > (10 * mm):
                    extra_compress = max(0.84, (x_max - x_cursor) / word_w)
                else:
                    advance_line()
                    margin_drift_mm = next_margin_drift(margin_drift_mm)
                    x_cursor = x_start + margin_drift_mm * mm
                    x_max = x_max_base - rng.uniform(0.0, 10.5) * min(1.4, org) * mm
                    line_slope = rng.uniform(-0.0032, 0.0032) * org
                    drift_y = 0.0
                    wrist_state = {
                        "start_x": x_cursor,
                        "span_pt": rng.uniform(46.0, 64.0) * mm,
                        "arch_pt": rng.uniform(0.24, 0.60) * org * mm * rng.choice([-1.0, 1.0]),
                        "base_y_off": rng.uniform(-0.24, 0.24) * org * mm,
                    }

            base_y = get_line_base_y()
            x_cursor, drift_y, slant_deg = place_word_tokens(
                word,
                x_cursor,
                base_y,
                line_slope,
                wrist_state,
                drift_y,
                slant_deg,
                x_max,
                fatigue,
                extra_compress=extra_compress,
            )

            clean_w = word.strip(".,!?;:\"'()").lower()
            ends_num_sym = word[-1] in "%°²³.,!?;:" or word[-1].isdigit()
            space_mult = 0.85 if clean_w in SHORT_CONNECTORS else (1.18 if ends_num_sym else 1.0)
            word_space = get_char_width(" ") * space_mult * (1.0 + rng.uniform(-0.18, 0.34) * org)
            x_cursor += word_space

        advance_line()

    meta = {
        "glyphs": glyphs,
        "stroke_w_norm": stroke_w_norm,
        "xh_ratio": xh_ratio,
        "natural_slant": natural_slant,
        "sym_w_scale": sym_w_scale,
        "glyph_scale": glyph_scale,
        "composite_cache": composite_cache,
    }
    return pages, meta


def generate_handwriting_pdf(
    text,
    profile_path=None,
    font_path=None,
    font_size=13,
    ink_hex="#13225E",
    top_margin_mm=38.0,
    left_margin_mm=28.0,
    right_margin_mm=15.0,
    line_spacing_mm=8.0,
    letter_spacing=1.0,
    realism_level=0.75,
    imperfection_level=1.0,
    bg_image_bytes=None,
    include_background=False,
    line_positions_mm=None,
    seed=42,
):
    """Generates a razor-sharp B-spline Vector PDF matching the live preview 1:1."""
    buffer = io.BytesIO()
    page_w, page_h = A4

    profile_data = None
    font_name = "CustomHandwriting"
    if profile_path is not None:
        profile_data = _load_profile(profile_path)
    elif font_path is not None:
        pdfmetrics.registerFont(TTFont(font_name, font_path))
    else:
        raise ValueError("No handwriting profile or font provided.")

    pages, meta = _compute_document_layout(
        text=text,
        profile_data=profile_data,
        font_name=font_name,
        font_size=font_size,
        ink_hex=ink_hex,
        top_margin_mm=top_margin_mm,
        left_margin_mm=left_margin_mm,
        right_margin_mm=right_margin_mm,
        line_spacing_mm=line_spacing_mm,
        letter_spacing=letter_spacing,
        realism_level=realism_level,
        imperfection_level=imperfection_level,
        line_positions_mm=line_positions_mm,
        seed=seed,
    )

    straight_bg_bytes = None
    if include_background and bg_image_bytes is not None:
        straight_bg_bytes = deskew_sheet_bytes(bg_image_bytes)

    c = canvas.Canvas(buffer, pagesize=A4)
    glyphs = meta["glyphs"]
    glyph_scale = meta["glyph_scale"]
    stroke_w_norm = meta["stroke_w_norm"]
    natural_slant = meta["natural_slant"]
    sym_w_scale = meta["sym_w_scale"]
    composite_cache = meta["composite_cache"]
    xh_ratio = meta["xh_ratio"]
    rng_stroke = random.Random(seed + 101)

    def get_composite(ch):
        if ch not in composite_cache:
            composite_cache[ch] = _build_composite_plan(ch, glyphs, xh_ratio)
        return composite_cache[ch]

    def draw_raw_glyph(data, warp, r, g, b, alpha, pen_press=0.14, bold_comp=False):
        gw = max(data["width"], 0.17)
        path = c.beginPath()
        for poly in data["paths"]:
            _add_smooth_bspline_contour(path, poly, glyph_scale, gw, warp)
        c.setFillColorRGB(r, g, b)
        c.setFillAlpha(alpha)
        c.setStrokeColorRGB(r, g, b)
        if bold_comp:
            c.setStrokeAlpha(alpha * 0.90)
            c.setLineWidth(max(0.45, glyph_scale * stroke_w_norm * 0.42))
        else:
            c.setStrokeAlpha(alpha * 0.30)
            c.setLineWidth(pen_press)
        c.setLineJoin(1)
        c.drawPath(path, stroke=1, fill=1, fillMode=FILL_EVEN_ODD)

    def draw_vector_glyph(ch, curr_data, warp, r, g, b, alpha, pen_press):
        if curr_data is not None:
            draw_raw_glyph(curr_data, warp, r, g, b, alpha, pen_press=pen_press, bold_comp=False)
            return

        comp = get_composite(ch)
        if comp is not None:
            cw = comp["width"]
            for part in comp["parts"]:
                kind = part[0]
                if kind == "glyph":
                    _, sub_ch, tx, ty, sx_p, sy_p, rot_p, bold_comp = part
                    sub_data = glyphs.get(sub_ch)
                    if sub_data is None:
                        continue
                    c.saveState()
                    c.translate(tx * glyph_scale, ty * glyph_scale)
                    if abs(rot_p) > 0.01:
                        c.rotate(rot_p)
                    c.scale(sx_p, sy_p)
                    draw_raw_glyph(sub_data, warp, r, g, b, alpha, pen_press=pen_press, bold_comp=bold_comp)
                    c.restoreState()
                elif kind == "stroke":
                    _, strokes, lw_mult = part
                    _draw_open_strokes_pdf(
                        c, strokes, cw, glyph_scale, stroke_w_norm, natural_slant, warp, r, g, b, alpha, rng_stroke, lw_mult=lw_mult
                    )
            return

        if ch in HANDDRAWN_SYMBOLS:
            sym = HANDDRAWN_SYMBOLS[ch]
            lw_mult = 0.96 if ch == "|" else 1.34
            c.saveState()
            c.scale(sym_w_scale, 1.0)
            _draw_open_strokes_pdf(
                c,
                sym["strokes"],
                sym["width"],
                glyph_scale,
                stroke_w_norm,
                natural_slant,
                warp,
                r,
                g,
                b,
                alpha,
                rng_stroke,
                lw_mult=lw_mult,
                sharp=(ch in SHARP_SYMBOLS),
            )
            c.restoreState()
            return

        c.saveState()
        c.setFillColorRGB(r, g, b)
        c.setFillAlpha(alpha)
        c.transform(1, 0, math.tan(math.radians(natural_slant)), 1, 0, 0)
        c.setFont("Helvetica-Oblique", font_size * 0.90)
        c.drawString(0, 0, ch)
        c.restoreState()

    for p_idx, page_items in enumerate(pages):
        if p_idx > 0:
            c.showPage()
        if straight_bg_bytes is not None:
            img = ImageReader(io.BytesIO(straight_bg_bytes))
            c.drawImage(img, 0, 0, width=page_w, height=page_h)

        for item in page_items:
            ch, curr_data, x_pt, y_pt, micro_rot, sx, sy, shear_x, warp, r, g, b, alpha, pen_press = item
            c.saveState()
            c.translate(x_pt, y_pt)
            c.rotate(micro_rot)
            c.transform(sx, 0, shear_x * sy, sy, 0, 0)

            if glyphs is not None:
                draw_vector_glyph(ch, curr_data, warp, r, g, b, alpha, pen_press)
            else:
                c.setFillColorRGB(r, g, b)
                c.setFillAlpha(alpha)
                c.setFont(font_name, font_size)
                c.drawString(0, 0, ch)
            c.restoreState()

    c.save()
    buffer.seek(0)
    return buffer.getvalue()


def render_live_preview_png(
    text,
    profile_data,
    font_size=13,
    ink_hex="#13225E",
    top_margin_mm=38.0,
    left_margin_mm=28.0,
    right_margin_mm=15.0,
    line_spacing_mm=8.0,
    letter_spacing=1.0,
    realism_level=0.75,
    imperfection_level=1.0,
    straight_bg_bytes=None,
    include_background=True,
    line_positions_mm=None,
    page_num=1,
    seed=42,
    preview_width=1050,
):
    """Fast, anti-aliased live preview renderer matching the exact vector PDF layout."""
    page_w, page_h = A4
    img_w = int(preview_width)
    img_h = int(round(img_w * (page_h / page_w)))
    pt_to_px = img_w / float(page_w)

    if include_background and straight_bg_bytes is not None:
        arr = np.frombuffer(straight_bg_bytes, np.uint8)
        bg = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        canvas_bgr = cv2.resize(bg, (img_w, img_h), interpolation=cv2.INTER_AREA) if bg is not None else np.full((img_h, img_w, 3), 252, dtype=np.uint8)
    else:
        canvas_bgr = np.full((img_h, img_w, 3), 252, dtype=np.uint8)

    if not text.strip() or profile_data is None:
        ok, buf = cv2.imencode(".png", canvas_bgr)
        return (buf.tobytes() if ok else None), 1

    pages, meta = _compute_document_layout(
        text=text,
        profile_data=profile_data,
        font_size=font_size,
        ink_hex=ink_hex,
        top_margin_mm=top_margin_mm,
        left_margin_mm=left_margin_mm,
        right_margin_mm=right_margin_mm,
        line_spacing_mm=line_spacing_mm,
        letter_spacing=letter_spacing,
        realism_level=realism_level,
        imperfection_level=imperfection_level,
        line_positions_mm=line_positions_mm,
        seed=seed,
    )

    total_pages = max(1, len(pages))
    p_idx = max(0, min(total_pages - 1, int(page_num) - 1))
    page_items = pages[p_idx]

    glyphs = meta["glyphs"]
    glyph_scale = meta["glyph_scale"]
    stroke_w_norm = meta["stroke_w_norm"]
    natural_slant = meta["natural_slant"]
    sym_w_scale = meta["sym_w_scale"]
    composite_cache = meta["composite_cache"]
    xh_ratio = meta["xh_ratio"]
    slant_shear = math.tan(math.radians(natural_slant))

    def get_composite(ch):
        if ch not in composite_cache:
            composite_cache[ch] = _build_composite_plan(ch, glyphs, xh_ratio)
        return composite_cache[ch]

    def transform_pts(local_pts, x_pt, y_pt, cos_r, sin_r, sx, sy, shear_x):
        out = []
        for lx, ly in local_pts:
            tx = sx * lx + (shear_x * sy) * ly
            ty = sy * ly
            rx = tx * cos_r - ty * sin_r + x_pt
            ry = tx * sin_r + ty * cos_r + y_pt
            out.append((rx * pt_to_px, (page_h - ry) * pt_to_px))
        return out

    def blend_filled_polys(polys_px, r, g, b, alpha, bold_comp=False):
        if not polys_px:
            return
        all_xy = [pt for poly in polys_px for pt in poly]
        if not all_xy:
            return
        xs = [p[0] for p in all_xy]
        ys = [p[1] for p in all_xy]
        x1 = max(0, int(math.floor(min(xs))) - 3)
        y1 = max(0, int(math.floor(min(ys))) - 3)
        x2 = min(img_w, int(math.ceil(max(xs))) + 4)
        y2 = min(img_h, int(math.ceil(max(ys))) + 4)
        bw, bh = x2 - x1, y2 - y1
        if bw <= 0 or bh <= 0:
            return

        ss = 2
        mask_hi = np.zeros((bh * ss, bw * ss), dtype=np.uint8)
        tmp_hi = np.zeros_like(mask_hi)
        for poly in polys_px:
            if len(poly) < 3:
                continue
            pts_arr = np.array(
                [[int(round((px - x1) * ss)), int(round((py - y1) * ss))] for px, py in poly],
                dtype=np.int32,
            )
            tmp_hi.fill(0)
            cv2.fillPoly(tmp_hi, [pts_arr], 255)
            mask_hi ^= tmp_hi

        if bold_comp:
            k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            mask_hi = cv2.dilate(mask_hi, k_dil, iterations=1)

        mask_1x = cv2.resize(mask_hi, (bw, bh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        a_map = (mask_1x * alpha)[..., None]
        roi = canvas_bgr[y1:y2, x1:x2].astype(np.float32)
        ink_bgr = np.array([b * 255.0, g * 255.0, r * 255.0], dtype=np.float32)
        canvas_bgr[y1:y2, x1:x2] = np.clip(roi * (1.0 - a_map) + ink_bgr * a_map, 0, 255).astype(np.uint8)

    def draw_open_strokes_px(strokes, gw, x_pt, y_pt, cos_r, sin_r, sx, sy, shear_x, warp, r, g, b, alpha, lw_mult=1.34, sharp=False):
        lw_px = max(1, int(round(glyph_scale * stroke_w_norm * lw_mult * pt_to_px)))
        ink_bgr = (int(b * 255), int(g * 255), int(r * 255))
        eff_warp = tuple(v * 0.20 for v in warp) if sharp else warp
        for stroke in strokes:
            local_pts = []
            for x, y in stroke:
                sx_pt = x + slant_shear * (y - 0.45)
                wx, wy = _warp_point(sx_pt, y, gw, eff_warp)
                local_pts.append((wx * glyph_scale, wy * glyph_scale))
            if len(local_pts) < 2:
                continue
            pts_px = transform_pts(local_pts, x_pt, y_pt, cos_r, sin_r, sx, sy, shear_x)
            pts_arr = np.array([[int(round(px)), int(round(py))] for px, py in pts_px], dtype=np.int32)
            cv2.polylines(canvas_bgr, [pts_arr], isClosed=False, color=ink_bgr, thickness=lw_px, lineType=cv2.LINE_AA)

    for item in page_items:
        ch, curr_data, x_pt, y_pt, micro_rot, sx, sy, shear_x, warp, r, g, b, alpha, pen_press = item
        rad = math.radians(micro_rot)
        cos_r, sin_r = math.cos(rad), math.sin(rad)

        if curr_data is not None:
            gw = max(curr_data["width"], 0.17)
            polys_px = [
                transform_pts(_sample_bspline_points(poly, glyph_scale, gw, warp), x_pt, y_pt, cos_r, sin_r, sx, sy, shear_x)
                for poly in curr_data["paths"]
            ]
            blend_filled_polys(polys_px, r, g, b, alpha, bold_comp=False)
            continue

        comp = get_composite(ch)
        if comp is not None:
            cw = comp["width"]
            for part in comp["parts"]:
                kind = part[0]
                if kind == "glyph":
                    _, sub_ch, tx_p, ty_p, sx_p, sy_p, rot_p, bold_comp = part
                    sub_data = glyphs.get(sub_ch)
                    if sub_data is None:
                        continue
                    sub_gw = max(sub_data["width"], 0.17)
                    polys_px = []
                    for poly in sub_data["paths"]:
                        sampled = _sample_bspline_points(poly, glyph_scale, sub_gw, warp)
                        shifted = [(px * sx_p + tx_p * glyph_scale, py * sy_p + ty_p * glyph_scale) for px, py in sampled]
                        polys_px.append(transform_pts(shifted, x_pt, y_pt, cos_r, sin_r, sx, sy, shear_x))
                    blend_filled_polys(polys_px, r, g, b, alpha, bold_comp=bold_comp)
                elif kind == "stroke":
                    _, strokes, lw_mult = part
                    draw_open_strokes_px(strokes, cw, x_pt, y_pt, cos_r, sin_r, sx, sy, shear_x, warp, r, g, b, alpha, lw_mult=lw_mult)
            continue

        if ch in HANDDRAWN_SYMBOLS:
            sym = HANDDRAWN_SYMBOLS[ch]
            lw_mult = 0.96 if ch == "|" else 1.34
            draw_open_strokes_px(
                sym["strokes"],
                sym["width"],
                x_pt,
                y_pt,
                cos_r,
                sin_r,
                sx * sym_w_scale,
                sy,
                shear_x,
                warp,
                r,
                g,
                b,
                alpha,
                lw_mult=lw_mult,
                sharp=(ch in SHARP_SYMBOLS),
            )

    ok, buf = cv2.imencode(".png", canvas_bgr)
    return (buf.tobytes() if ok else None), total_pages