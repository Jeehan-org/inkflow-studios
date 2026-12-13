import io
import json
import math
import os
import cv2
import numpy as np
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm

# 120-character 1-page A4 sheet (10 cols x 12 rows):
# A-Z (26), a-z (26), 0-9 (10), standard symbols (31), basic math (4), + 23 arrows/Greek/math/currency symbols
BASE_CHARS = list(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "abcdefghijklmnopqrstuvwxyz"
    "0123456789"
    ".,?!:;'\"()[]{}-_+=*/\\|&@#$%<>~^"
    "°±×÷"
    "→←↔⇒↑↓∞π≤≥≠≈√θαβΔΣΩλμ₹∝"
)
TEMPLATE_SLOTS = [(ch, ch) for ch in BASE_CHARS]
CHARS = [key for key, _ in TEMPLATE_SLOTS]

PAGE_W_MM = 210.0
PAGE_H_MM = 297.0
MARKER_OFFSET_MM = 10.0
MARKER_SIZE_MM = 9.0

COLS = 10
ROWS = 12
GRID_LEFT_MM = 15.0
GRID_TOP_MM = 26.0
CELL_W_MM = 18.0
CELL_H_MM = 20.5
LABEL_H_MM = 4.5
BASELINE_FROM_BOT_MM = 3.5

# Miniature vector strokes for non-WinAnsi Unicode labels so the PDF template never prints blank squares
LABEL_VECTOR_ICONS = {
    "→": [[(0.10, 0.50), (0.90, 0.50)], [(0.65, 0.78), (0.90, 0.50), (0.65, 0.22)]],
    "←": [[(0.90, 0.50), (0.10, 0.50)], [(0.35, 0.78), (0.10, 0.50), (0.35, 0.22)]],
    "↔": [[(0.10, 0.50), (0.90, 0.50)], [(0.32, 0.74), (0.10, 0.50), (0.32, 0.26)], [(0.68, 0.74), (0.90, 0.50), (0.68, 0.26)]],
    "⇒": [[(0.10, 0.62), (0.72, 0.62)], [(0.10, 0.38), (0.72, 0.38)], [(0.62, 0.80), (0.90, 0.50), (0.62, 0.20)]],
    "↑": [[(0.50, 0.12), (0.50, 0.88)], [(0.24, 0.62), (0.50, 0.88), (0.76, 0.62)]],
    "↓": [[(0.50, 0.88), (0.50, 0.12)], [(0.24, 0.38), (0.50, 0.12), (0.76, 0.38)]],
    "∞": [[(0.50, 0.50), (0.32, 0.72), (0.12, 0.64), (0.12, 0.36), (0.32, 0.28), (0.50, 0.50), (0.68, 0.72), (0.88, 0.64), (0.88, 0.36), (0.68, 0.28), (0.50, 0.50)]],
    "π": [[(0.14, 0.74), (0.86, 0.74)], [(0.34, 0.74), (0.30, 0.20)], [(0.66, 0.74), (0.66, 0.24), (0.76, 0.20)]],
    "≤": [[(0.76, 0.84), (0.24, 0.60), (0.76, 0.36)], [(0.24, 0.18), (0.76, 0.18)]],
    "≥": [[(0.24, 0.84), (0.76, 0.60), (0.24, 0.36)], [(0.24, 0.18), (0.76, 0.18)]],
    "≠": [[(0.18, 0.64), (0.82, 0.64)], [(0.18, 0.36), (0.82, 0.36)], [(0.30, 0.14), (0.70, 0.86)]],
    "≈": [[(0.14, 0.62), (0.32, 0.74), (0.50, 0.62), (0.68, 0.50), (0.86, 0.62)], [(0.14, 0.34), (0.32, 0.46), (0.50, 0.34), (0.68, 0.22), (0.86, 0.34)]],
    "√": [[(0.12, 0.46), (0.24, 0.46), (0.38, 0.16), (0.58, 0.84), (0.88, 0.84)]],
    "θ": [[(0.50, 0.86), (0.26, 0.70), (0.26, 0.30), (0.50, 0.14), (0.74, 0.30), (0.74, 0.70), (0.50, 0.86)], [(0.26, 0.50), (0.74, 0.50)]],
    "α": [[(0.82, 0.72), (0.60, 0.34), (0.38, 0.20), (0.18, 0.34), (0.18, 0.64), (0.38, 0.76), (0.60, 0.58), (0.76, 0.24), (0.86, 0.22)]],
    "β": [[(0.28, 0.08), (0.28, 0.84), (0.56, 0.88), (0.68, 0.72), (0.42, 0.54), (0.72, 0.42), (0.70, 0.20), (0.38, 0.18)]],
    "Δ": [[(0.50, 0.86), (0.16, 0.16), (0.84, 0.16), (0.50, 0.86)]],
    "Σ": [[(0.80, 0.84), (0.20, 0.84), (0.54, 0.50), (0.20, 0.16), (0.80, 0.16)]],
    "Ω": [[(0.14, 0.18), (0.34, 0.18), (0.22, 0.52), (0.32, 0.80), (0.50, 0.88), (0.68, 0.80), (0.78, 0.52), (0.66, 0.18), (0.86, 0.18)]],
    "λ": [[(0.24, 0.84), (0.40, 0.84), (0.74, 0.16)], [(0.52, 0.56), (0.24, 0.16)]],
    "μ": [[(0.26, 0.08), (0.26, 0.74)], [(0.26, 0.36), (0.44, 0.24), (0.64, 0.34), (0.66, 0.74)], [(0.66, 0.32), (0.76, 0.24)]],
    "₹": [[(0.22, 0.82), (0.78, 0.82)], [(0.22, 0.62), (0.76, 0.62)], [(0.42, 0.82), (0.60, 0.68), (0.58, 0.48), (0.36, 0.38), (0.24, 0.38), (0.68, 0.14)]],
    "∝": [[(0.82, 0.70), (0.64, 0.50), (0.42, 0.30), (0.20, 0.36), (0.20, 0.64), (0.42, 0.70), (0.64, 0.50), (0.82, 0.30)]],
}

PREVIEW_ASCII_LABELS = {
    "→": "->", "←": "<-", "↔": "<->", "⇒": "=>", "↑": "up", "↓": "dn",
    "∞": "inf", "π": "pi", "≤": "<=", "≥": ">=", "≠": "!=", "≈": "~=",
    "√": "sqrt", "θ": "th", "α": "a", "β": "B", "Δ": "Del", "Σ": "Sum",
    "Ω": "Ohm", "λ": "lam", "μ": "mu", "₹": "Rs", "∝": "prop",
    "°": "deg", "±": "+-", "×": "x", "÷": "div",
}


def _base_char(slot_key):
    return slot_key.split("__")[0]


def _draw_template_label(c, label, x_center_mm, y_bot_mm, box_h_mm):
    """Renders crisp header labels, using miniature vector icons for Unicode math/Greek/arrow symbols."""
    if label in LABEL_VECTOR_ICONS:
        icon_s = (box_h_mm * 0.74) * mm
        ox = x_center_mm * mm - icon_s / 2.0
        oy = (y_bot_mm + box_h_mm * 0.13) * mm
        c.saveState()
        c.setStrokeColorRGB(0.18, 0.18, 0.18)
        c.setLineWidth(0.82)
        c.setLineCap(1)
        c.setLineJoin(1)
        p = c.beginPath()
        for stroke in LABEL_VECTOR_ICONS[label]:
            p.moveTo(ox + stroke[0][0] * icon_s, oy + stroke[0][1] * icon_s)
            for pt in stroke[1:]:
                p.lineTo(ox + pt[0] * icon_s, oy + pt[1] * icon_s)
        c.drawPath(p, stroke=1, fill=0)
        c.restoreState()
    else:
        c.setFillColorRGB(0.20, 0.20, 0.20)
        c.setFont("Helvetica-Bold", 8.2)
        c.drawCentredString(x_center_mm * mm, (y_bot_mm + 1.15) * mm, label)


def generate_template_pdf():
    """Creates a printable 1-page A4 120-character handwriting capture sheet with 4 corner markers."""
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=A4)

    c.setFillColorRGB(0, 0, 0)
    corners = [
        (MARKER_OFFSET_MM, PAGE_H_MM - MARKER_OFFSET_MM - MARKER_SIZE_MM),
        (PAGE_W_MM - MARKER_OFFSET_MM - MARKER_SIZE_MM, PAGE_H_MM - MARKER_OFFSET_MM - MARKER_SIZE_MM),
        (MARKER_OFFSET_MM, MARKER_OFFSET_MM),
        (PAGE_W_MM - MARKER_OFFSET_MM - MARKER_SIZE_MM, MARKER_OFFSET_MM),
    ]
    for cx, cy in corners:
        c.rect(cx * mm, cy * mm, MARKER_SIZE_MM * mm, MARKER_SIZE_MM * mm, fill=1, stroke=0)

    c.setFont("Helvetica-Bold", 12.0)
    c.drawCentredString(
        (PAGE_W_MM / 2) * mm,
        (PAGE_H_MM - 14.0) * mm,
        f"1-Page Handwriting Capture Sheet ({len(TEMPLATE_SLOTS)} Characters & Symbols)",
    )
    c.setFont("Helvetica", 7.8)
    c.setFillColorRGB(0.3, 0.3, 0.3)
    c.drawCentredString(
        (PAGE_W_MM / 2) * mm,
        (PAGE_H_MM - 19.5) * mm,
        "Write each character neatly in its white box with a dark pen. Keep all 4 black corner squares visible in your photo.",
    )

    for idx, (key, label) in enumerate(TEMPLATE_SLOTS):
        row = idx // COLS
        col = idx % COLS

        x_mm = GRID_LEFT_MM + col * CELL_W_MM
        y_top_mm = PAGE_H_MM - (GRID_TOP_MM + row * CELL_H_MM)
        y_bot_mm = y_top_mm - CELL_H_MM

        c.setStrokeColorRGB(0.65, 0.65, 0.65)
        c.setLineWidth(0.55)
        c.rect(x_mm * mm, y_bot_mm * mm, CELL_W_MM * mm, CELL_H_MM * mm, fill=0, stroke=1)

        c.setFillColorRGB(0.94, 0.95, 0.97)
        c.rect(x_mm * mm, (y_top_mm - LABEL_H_MM) * mm, CELL_W_MM * mm, LABEL_H_MM * mm, fill=1, stroke=1)

        _draw_template_label(c, label, x_mm + CELL_W_MM / 2.0, y_top_mm - LABEL_H_MM, LABEL_H_MM)

        baseline_y = y_bot_mm + BASELINE_FROM_BOT_MM
        c.setStrokeColorRGB(0.84, 0.89, 0.96)
        c.setDash(2, 2)
        c.line((x_mm + 1.8) * mm, baseline_y * mm, (x_mm + CELL_W_MM - 1.8) * mm, baseline_y * mm)
        c.setDash()

    c.save()
    buffer.seek(0)
    return buffer.getvalue()


def _find_corner_markers(gray):
    """Detects the 4 printed black corner squares while ignoring desk edges or dark background objects."""
    h, w = gray.shape[:2]
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 10
    )

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = (w * h) * 0.0003
    max_area = (w * h) * 0.02

    strict_candidates = []
    relaxed_candidates = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if not (min_area < area < max_area):
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if x <= 3 or y <= 3 or (x + bw) >= (w - 3) or (y + bh) >= (h - 3):
            continue
        aspect = bw / float(bh)
        extent = area / float(bw * bh)
        if not (0.70 < aspect < 1.35 and extent > 0.62):
            continue

        cx, cy = x + bw / 2.0, y + bh / 2.0
        inner_mean = float(np.mean(gray[y : y + bh, x : x + bw]))
        pad = max(6, int(min(bw, bh) * 0.45))
        rx1, ry1 = max(0, x - pad), max(0, y - pad)
        rx2, ry2 = min(w, x + bw + pad), min(h, y + bh + pad)
        ring_region = gray[ry1:ry2, rx1:rx2]
        ring_mean = float(np.percentile(ring_region, 80))

        relaxed_candidates.append((cx, cy))
        if inner_mean < 125 and (ring_mean - inner_mean) > 35:
            strict_candidates.append((cx, cy))

    candidates = strict_candidates if len(strict_candidates) >= 4 else relaxed_candidates
    if len(candidates) < 4:
        return None

    pts = np.array(candidates, dtype="float32")
    img_corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype="float32")
    ordered = []
    for corner in img_corners:
        dists = np.linalg.norm(pts - corner, axis=1)
        ordered.append(pts[np.argmin(dists)])

    return np.array(ordered, dtype="float32")


def _exact_template_grid(px_per_mm=14.0):
    """Returns exact millimeter-locked column and writing-row pixel bounds (100% immune to row shifting)."""
    col_edges = [(GRID_LEFT_MM + c * CELL_W_MM) * px_per_mm for c in range(COLS + 1)]
    write_rows = [
        (
            (GRID_TOP_MM + r * CELL_H_MM + LABEL_H_MM) * px_per_mm,
            (GRID_TOP_MM + (r + 1) * CELL_H_MM) * px_per_mm,
        )
        for r in range(ROWS)
    ]
    return col_edges, write_rows


def _hysteresis_ink_mask(ink_diff, high_thresh, low_thresh):
    """Traces full fine-pen strokes connected to strong dark ink while ignoring faint printed baselines."""
    strong = (ink_diff >= high_thresh).astype(np.uint8) * 255
    weak = (ink_diff >= low_thresh).astype(np.uint8) * 255
    num_labels, labels = cv2.connectedComponents(weak, connectivity=8)
    result = np.zeros_like(weak)
    for lbl in range(1, num_labels):
        comp_mask = labels == lbl
        if np.any(strong[comp_mask] > 0):
            result[comp_mask] = 255
    return result


def _bbox_distance(a, b):
    dx = max(0.0, max(a[0] - b[2], b[0] - a[2]))
    dy = max(0.0, max(a[1] - b[3], b[1] - a[3]))
    return math.hypot(dx, dy)


def _filter_cell_components(ch, binary_1x, ink_diff, s=1.4):
    """Keeps complete handwritten strokes (including arrows, math, and Greek symbols) while rejecting borders and baseline specks."""
    cell_h, cell_w = binary_1x.shape[:2]
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_1x, connectivity=8)

    dot_punct = set(".,'-")
    symbol_single = set("_/\\|()[]{}<>~^°∞√αβΔΣΩλμ∝")
    multi_part_symbols = set("=%÷±#*→←↔⇒↑↓π≤≥≠≈₹θ")
    min_px = max(2, int(2 * s * s)) if ch in ".,:;!?'\"-°÷" else max(3, int(3 * s * s))

    comps = []
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < min_px:
            continue
        cx = int(stats[lbl, cv2.CC_STAT_LEFT])
        cy = int(stats[lbl, cv2.CC_STAT_TOP])
        cw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        ch_box = int(stats[lbl, cv2.CC_STAT_HEIGHT])

        on_edge = (cx <= 3) or (cy <= 3) or (cx + cw >= cell_w - 4) or (cy + ch_box >= cell_h - 4)
        fill_ratio = area / float(max(1, cw * ch_box))

        is_straight_border = on_edge and (
            (cw > cell_w * 0.48 and ch_box < cell_h * 0.16)
            or (ch_box > cell_h * 0.48 and cw < cell_w * 0.16)
        )
        is_l_frame = on_edge and (cw > cell_w * 0.55 and ch_box > cell_h * 0.55 and fill_ratio < 0.24)
        if is_straight_border or is_l_frame:
            continue

        mask = labels == lbl
        peak = float(np.max(ink_diff[mask]))
        mean = float(np.mean(ink_diff[mask]))
        comps.append(
            {
                "lbl": lbl,
                "area": area,
                "bbox": (cx, cy, cx + cw, cy + ch_box),
                "cw": cw,
                "ch": ch_box,
                "xc": cx + cw / 2.0,
                "yc": cy + ch_box / 2.0,
                "peak": peak,
                "mean": mean,
            }
        )

    if not comps:
        return np.zeros_like(binary_1x)

    def is_baseline_dash(c):
        if ch in "_,.-:;!?÷±=≤≥≠≈":
            return False
        in_base_band = (cell_h * 0.62) <= c["yc"] <= (cell_h * 0.96)
        is_small_speck = c["ch"] <= int(8 * s) and c["area"] < int(60 * s * s)
        is_flat_dash = c["cw"] > c["ch"] * 1.4 and c["area"] < int(80 * s * s)
        return in_base_band and (is_small_speck or is_flat_dash)

    selected = []

    if ch in dot_punct:
        candidates = comps
        if ch in ".,":
            non_flat = [c for c in comps if not (c["cw"] > c["ch"] * 2.4 and c["ch"] <= int(4 * s))]
            if non_flat:
                candidates = non_flat
        best = max(candidates, key=lambda c: c["peak"] * math.sqrt(c["area"]))
        selected = [best]

    elif ch in symbol_single:
        non_dash = [c for c in comps if not is_baseline_dash(c)] or comps
        main = max(non_dash, key=lambda c: c["area"] * c["mean"])
        selected = [main]
        for c in non_dash:
            if c["lbl"] == main["lbl"]:
                continue
            if c["peak"] >= main["peak"] * 0.36 and _bbox_distance(main["bbox"], c["bbox"]) <= (18.0 * s):
                selected.append(c)

    elif ch in multi_part_symbols:
        max_peak = max(c["peak"] for c in comps)
        strong = [
            c
            for c in comps
            if c["peak"] >= max_peak * 0.35 and not (is_baseline_dash(c) and c["peak"] < max_peak * 0.72)
        ]
        selected = strong if strong else [max(comps, key=lambda c: c["peak"] * math.sqrt(c["area"]))]

    elif ch in "ij":
        max_peak = max(c["peak"] for c in comps)
        strong = [c for c in comps if c["peak"] >= max_peak * 0.32 and not is_baseline_dash(c)]
        if len(strong) >= 2:
            best_pair = None
            best_score = -1.0
            for idx_a in range(len(strong)):
                for idx_b in range(idx_a + 1, len(strong)):
                    a, b = strong[idx_a], strong[idx_b]
                    if abs(a["xc"] - b["xc"]) <= (26.0 * s) and abs(a["yc"] - b["yc"]) >= (3.5 * s):
                        sc = (a["area"] * a["mean"]) + (b["area"] * b["mean"])
                        if sc > best_score:
                            best_score = sc
                            best_pair = [a, b]
            selected = best_pair if best_pair else [max(strong, key=lambda c: c["area"] * c["mean"])]
        elif strong:
            selected = [max(strong, key=lambda c: c["area"] * c["mean"])]
        else:
            selected = [max(comps, key=lambda c: c["area"] * c["mean"])]

    elif ch in "!?":
        main = max(comps, key=lambda c: c["area"] * c["mean"])
        selected = [main]
        mx1, _, mx2, my2 = main["bbox"]
        dots = [
            c
            for c in comps
            if c["lbl"] != main["lbl"]
            and c["yc"] > my2 - int(4 * s)
            and (mx1 - int(18 * s)) <= c["xc"] <= (mx2 + int(18 * s))
            and _bbox_distance(main["bbox"], c["bbox"]) <= (34.0 * s)
            and c["peak"] >= main["peak"] * 0.36
        ]
        if dots:
            selected.append(max(dots, key=lambda c: c["peak"] * math.sqrt(c["area"])))

    elif ch in ":;":
        max_peak = max(c["peak"] for c in comps)
        strong = [c for c in comps if c["peak"] >= max_peak * 0.42]
        if len(strong) >= 2:
            best_pair = None
            best_score = -1.0
            for i in range(len(strong)):
                for j in range(i + 1, len(strong)):
                    a, b = strong[i], strong[j]
                    if abs(a["xc"] - b["xc"]) <= (22.0 * s) and abs(a["yc"] - b["yc"]) >= (4.0 * s):
                        sc = (a["peak"] + b["peak"]) * math.sqrt(a["area"] + b["area"])
                        if sc > best_score:
                            best_score = sc
                            best_pair = [a, b]
            selected = best_pair if best_pair else [max(strong, key=lambda c: c["peak"] * math.sqrt(c["area"]))]
        else:
            selected = [max(comps, key=lambda c: c["peak"] * math.sqrt(c["area"]))]

    elif ch == '"':
        max_peak = max(c["peak"] for c in comps)
        upper = [c for c in comps if c["yc"] < cell_h * 0.72 and c["peak"] >= max_peak * 0.42]
        upper.sort(key=lambda c: c["peak"] * math.sqrt(c["area"]), reverse=True)
        selected = upper[:2] if upper else [max(comps, key=lambda c: c["peak"] * math.sqrt(c["area"]))]

    else:
        single_stroke_chars = set("0123689OoCcSsUuVvWwNnMmRrEeAaBbDdGgHhLlPpQqYyZz")
        non_dash = [c for c in comps if not is_baseline_dash(c)] or comps
        main = max(non_dash, key=lambda c: c["area"] * c["mean"])
        selected = [main]
        if ch not in single_stroke_chars:
            for c in non_dash:
                if c["lbl"] == main["lbl"]:
                    continue
                if c["peak"] < main["peak"] * 0.44:
                    continue
                dist = _bbox_distance(main["bbox"], c["bbox"])
                is_close_lift = dist <= (7.5 * s) and c["area"] >= int(7 * s * s)
                is_real_stroke = dist <= (22.0 * s) and c["area"] >= max(int(18 * s * s), int(main["area"] * 0.12))
                if is_close_lift or is_real_stroke:
                    selected.append(c)

    clean = np.zeros_like(binary_1x)
    for c in selected:
        clean[labels == c["lbl"]] = 255
    return clean


def _weighted_median(values, weights):
    idx = np.argsort(values)
    v = values[idx]
    w = weights[idx]
    cum = np.cumsum(w)
    return float(v[np.searchsorted(cum, cum[-1] * 0.5)])


def _measure_vertical_tilt(clean_1x):
    """Measures stroke slant in degrees from vertical (+ = right-leaning italic, - = left-leaning)."""
    padded = cv2.copyMakeBorder(clean_1x, 6, 6, 6, 6, cv2.BORDER_CONSTANT, value=0)
    smooth = cv2.GaussianBlur(padded.astype(np.float32), (5, 5), 1.0)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    max_mag = float(np.max(mag))
    if max_mag < 1e-3:
        return None

    mask = (mag > max_mag * 0.28) & (np.abs(gx) > np.abs(gy) * 1.15)
    if np.count_nonzero(mask) < 12:
        return None

    gxv = gx[mask]
    gyv = gy[mask]
    w = mag[mask]
    flip = gxv < 0
    gxv = np.where(flip, -gxv, gxv)
    gyv = np.where(flip, -gyv, gyv)
    angles = np.degrees(np.arctan2(gyv, gxv))
    return _weighted_median(angles, w)


def _measure_horizontal_tilt(clean_1x):
    """Measures tilt of a horizontal bar (e.g. '-', '=') in degrees."""
    padded = cv2.copyMakeBorder(clean_1x, 6, 6, 6, 6, cv2.BORDER_CONSTANT, value=0)
    smooth = cv2.GaussianBlur(padded.astype(np.float32), (5, 5), 1.0)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    max_mag = float(np.max(mag))
    if max_mag < 1e-3:
        return None

    mask = (mag > max_mag * 0.28) & (np.abs(gy) > np.abs(gx) * 1.15)
    if np.count_nonzero(mask) < 8:
        return None

    gxv = gx[mask]
    gyv = gy[mask]
    w = mag[mask]
    flip = gyv < 0
    gxv = np.where(flip, -gxv, gxv)
    gyv = np.where(flip, -gyv, gyv)
    angles = np.degrees(np.arctan2(gxv, gyv))
    return _weighted_median(angles, w)


def _crop_and_deskew_glyph(clean_1x, ink_diff, bx, by, bw, bh, rot_deg=0.0):
    """Extracts a tight padded glyph patch and rotates it to fix accidental box tilt."""
    h, w = clean_1x.shape[:2]
    margin = 4
    x1 = max(0, bx - margin)
    y1 = max(0, by - margin)
    x2 = min(w, bx + bw + margin)
    y2 = min(h, by + bh + margin)

    c_crop = clean_1x[y1:y2, x1:x2]
    d_crop = ink_diff[y1:y2, x1:x2]

    pad = max(14, int(max(bw, bh) * 0.35))
    c_pad = cv2.copyMakeBorder(c_crop, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    d_pad = cv2.copyMakeBorder(d_crop, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)

    if abs(rot_deg) > 0.25:
        ph, pw = c_pad.shape[:2]
        mat = cv2.getRotationMatrix2D((pw / 2.0, ph / 2.0), rot_deg, 1.0)
        c_rot = cv2.warpAffine(c_pad, mat, (pw, ph), flags=cv2.INTER_LINEAR, borderValue=0)
        c_pad = (c_rot >= 127).astype(np.uint8) * 255
        d_pad = cv2.warpAffine(d_pad, mat, (pw, ph), flags=cv2.INTER_CUBIC, borderValue=0)

    return c_pad, d_pad


def _normalize_hi_stroke_width(hi_mask, target_sw_hi, bch):
    """Gently equalizes stroke thickness across all characters so no single letter looks too thin or too thick."""
    if bch in ".,:;!?'\"°":
        return hi_mask
    dt = cv2.distanceTransform(hi_mask, cv2.DIST_L2, 5)
    pos = dt[dt > 0]
    if pos.size < 25:
        return hi_mask
    curr_sw = float(np.percentile(pos, 85)) * 2.0
    if curr_sw < target_sw_hi * 0.84:
        k_sz = 3 if (target_sw_hi - curr_sw) < 4.5 else 5
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
        return cv2.dilate(hi_mask, kern, iterations=1)
    if curr_sw > target_sw_hi * 1.24 and curr_sw > 14.0:
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        eroded = cv2.erode(hi_mask, kern, iterations=1)
        if np.count_nonzero(eroded) > np.count_nonzero(hi_mask) * 0.55:
            return eroded
    return hi_mask


def _taubin_smooth_contour(cnt, iterations=6):
    """Smooths closed contours with zero shrinkage, removing 100% of pixel stair-stepping."""
    pts = cnt.reshape(-1, 2).astype(np.float32)
    if len(pts) < 6:
        return pts
    lam, mu = 0.33, -0.34
    for _ in range(iterations):
        avg = 0.5 * (np.roll(pts, 1, axis=0) + np.roll(pts, -1, axis=0))
        pts = pts + lam * (avg - pts)
        avg = 0.5 * (np.roll(pts, 1, axis=0) + np.roll(pts, -1, axis=0))
        pts = pts + mu * (avg - pts)
    return pts


def _resample_closed_contour(pts, step_px=5.2, min_pts=10, max_pts=72):
    """Resamples a closed contour at uniform arc-length intervals so B-spline rendering has zero kinks or overshoots."""
    if len(pts) < 3:
        return pts
    closed = np.vstack([pts, pts[0:1]])
    diffs = np.diff(closed, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    total_len = float(np.sum(seg_lens))
    if total_len < 1e-3:
        return pts[: min(len(pts), min_pts)]

    n_out = int(round(total_len / step_px))
    n_out = max(min_pts, min(max_pts, n_out))
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    targets = np.linspace(0.0, total_len, n_out, endpoint=False)

    out = np.empty((n_out, 2), dtype=np.float32)
    idx = np.searchsorted(cum, targets, side="right") - 1
    idx = np.clip(idx, 0, len(seg_lens) - 1)
    denom = np.where(seg_lens[idx] > 1e-6, seg_lens[idx], 1.0)
    t = (targets - cum[idx]) / denom
    out[:, 0] = closed[idx, 0] + t * diffs[idx, 0]
    out[:, 1] = closed[idx, 1] + t * diffs[idx, 1]
    return out


def _compute_optical_profiles(paths, num_bands=5):
    """Computes 5-band left/right ink-edge profiles (y in [-0.15, 1.05]) for true OpenType-style optical kerning."""
    y_min, y_max = -0.15, 1.05
    band_h = (y_max - y_min) / float(num_bands)
    left_p = [None] * num_bands
    right_p = [None] * num_bands

    for poly in paths:
        n = len(poly)
        for i in range(n):
            x1, y1 = poly[i]
            x2, y2 = poly[(i + 1) % n]
            for t in (0.0, 0.5):
                px = x1 + (x2 - x1) * t
                py = y1 + (y2 - y1) * t
                b = int((py - y_min) / band_h)
                if 0 <= b < num_bands:
                    if left_p[b] is None or px < left_p[b]:
                        left_p[b] = round(px, 4)
                    if right_p[b] is None or px > right_p[b]:
                        right_p[b] = round(px, 4)

    return left_p, right_p


def _build_profile_preview(extracted_masks):
    """Creates a crisp 10x12 contact sheet of all 120 captured characters."""
    tile_w, tile_h = 64, 72
    canvas_img = np.full((ROWS * tile_h + 16, COLS * tile_w + 16, 3), 252, dtype=np.uint8)

    for idx, (key, label) in enumerate(TEMPLATE_SLOTS):
        r = idx // COLS
        c = idx % COLS
        ox = 8 + c * tile_w
        oy = 8 + r * tile_h

        cv2.rectangle(canvas_img, (ox, oy), (ox + tile_w - 4, oy + tile_h - 4), (226, 232, 240), 1)
        disp_lbl = PREVIEW_ASCII_LABELS.get(label, label if label.isascii() else key)
        cv2.putText(
            canvas_img,
            disp_lbl,
            (ox + 4, oy + 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34 if len(disp_lbl) > 2 else 0.40,
            (100, 116, 139),
            1,
            cv2.LINE_AA,
        )

        mask = extracted_masks.get(key)
        if mask is None:
            cv2.putText(
                canvas_img,
                "!",
                (ox + 25, oy + 48),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.60,
                (68, 68, 239),
                2,
                cv2.LINE_AA,
            )
            continue

        mh, mw = mask.shape[:2]
        avail_w, avail_h = tile_w - 16, tile_h - 24
        scale = min(avail_w / float(mw), avail_h / float(mh))
        nw, nh = max(1, int(mw * scale)), max(1, int(mh * scale))
        resized = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_AREA)

        px = ox + (tile_w - 4 - nw) // 2
        py = oy + 18 + (avail_h - nh) // 2
        roi = canvas_img[py : py + nh, px : px + nw]
        roi[resized > 127] = (110, 42, 22)

    ok, buf = cv2.imencode(".png", canvas_img)
    return buf.tobytes() if ok else None


def scan_template_to_profile(image_bytes, profile_name, profiles_dir="handwriting_profiles"):
    """Extracts all 120 glyphs with unified stroke thickness, uniform B-spline contours, and Handwriting DNA."""
    arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not read the uploaded image.")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    src_pts = _find_corner_markers(gray)
    if src_pts is None:
        raise ValueError(
            "Could not detect all 4 black corner squares. Make sure the entire sheet is flat and clearly lit."
        )

    px_per_mm = 14.0
    s = px_per_mm / 10.0
    out_w = int(PAGE_W_MM * px_per_mm)
    out_h = int(PAGE_H_MM * px_per_mm)

    center_offset = (MARKER_OFFSET_MM + MARKER_SIZE_MM / 2.0) * px_per_mm
    dst_pts = np.array(
        [
            [center_offset, center_offset],
            [out_w - center_offset, center_offset],
            [out_w - center_offset, out_h - center_offset],
            [center_offset, out_h - center_offset],
        ],
        dtype="float32",
    )

    matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(gray, matrix, (out_w, out_h), flags=cv2.INTER_CUBIC)

    col_edges, write_rows = _exact_template_grid(px_per_mm=px_per_mm)
    bg_sz = max(19, int(19 * s) | 1)
    bg_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bg_sz, bg_sz))

    # PASS 0: Measure global pen-ink darkness across alphabet cells
    cell_diffs = {}
    ink_peaks = []
    pad_x = int(1.6 * px_per_mm)
    pad_top = int(1.2 * px_per_mm)
    pad_bot = int(1.2 * px_per_mm)

    for idx, (slot_key, _) in enumerate(TEMPLATE_SLOTS):
        row = idx // COLS
        col = idx % COLS
        if row >= len(write_rows) or col >= COLS:
            continue
        x1 = int(col_edges[col]) + pad_x
        x2 = int(col_edges[col + 1]) - pad_x
        y1 = int(write_rows[row][0]) + pad_top
        y2 = int(write_rows[row][1]) - pad_bot
        if x2 <= x1 + 12 or y2 <= y1 + 12:
            continue

        cell = warped[y1:y2, x1:x2]
        local_bg = cv2.morphologyEx(cell, cv2.MORPH_CLOSE, bg_kernel)
        ink_diff = cv2.subtract(local_bg, cell)
        cell_diffs[slot_key] = ink_diff

        bch = _base_char(slot_key)
        if bch.isascii() and bch.isalpha():
            p99 = float(np.percentile(ink_diff, 99.4))
            if p99 > 30:
                ink_peaks.append(p99)

    global_ink = float(np.median(ink_peaks)) if ink_peaks else 90.0
    base_high = max(26, min(56, int(global_ink * 0.38)))
    base_low = max(15, min(30, int(global_ink * 0.19)))

    # PASS 1: Extract clean masks & measure Handwriting DNA
    raw_cells = {}
    cap_heights = []
    x_heights = []
    stroke_diams = []
    slant_samples = []
    lower_widths = []

    cap_sample_set = set("ABCDEFGHKLMNPRTUWXYZ")
    x_height_set = set("acemnorsuvwxz")
    slant_ref_set = set("BDEFHIKLMNPRTbdhkl1")
    tilt_fix_set = set("BDEFHIKLMNPRTUbdfhijklmnpqrtu1!()[]|")
    bowl_descender_set = set("gpqμ")
    center_symbol_set = set("-+:=*<>~±×÷→←↔⇒≤≥≠≈∞∝")
    full_center_punct = set("()[]{}|/\\↑↓√")
    quote_set = set("'\"°^")

    for slot_key, ink_diff in cell_diffs.items():
        bch = _base_char(slot_key)
        cell_peak = float(np.max(ink_diff))
        if cell_peak < max(22.0, global_ink * 0.28):
            continue

        high_mult = 0.33 if bch in "ij{}()[]~f&÷±°→←↔⇒↑↓π≤≥≠≈₹θ" else 0.39
        cell_high = max(base_high, int(cell_peak * high_mult))
        cell_low = max(base_low, int(cell_peak * 0.19))

        binary_1x = _hysteresis_ink_mask(ink_diff, cell_high, cell_low)
        if np.count_nonzero(binary_1x) < 2:
            binary_1x = (ink_diff >= max(20, int(cell_peak * 0.45))).astype(np.uint8) * 255

        clean_1x = _filter_cell_components(bch, binary_1x, ink_diff, s=s)
        ys, xs = np.where(clean_1x > 0)
        if xs.size == 0:
            continue

        bx, by = int(xs.min()), int(ys.min())
        bw, bh = int(xs.max() - bx + 1), int(ys.max() - by + 1)
        raw_cells[slot_key] = (clean_1x, ink_diff, cell_low, bx, by, bw, bh)

        if bch in cap_sample_set and bh >= int(14 * s):
            cap_heights.append(bh)
        if bch in x_height_set and bh >= int(8 * s):
            x_heights.append(bh)
            lower_widths.append(bw)
        if bch.isascii() and bch.isalpha():
            dt = cv2.distanceTransform(clean_1x, cv2.DIST_L2, 5)
            pos = dt[dt > 0]
            if pos.size > 10:
                stroke_diams.append(float(np.percentile(pos, 85)) * 2.0)
        if bch in slant_ref_set and bh >= int(14 * s):
            ang = _measure_vertical_tilt(clean_1x)
            if ang is not None and -24.0 <= ang <= 24.0:
                slant_samples.append(ang)

    if len(raw_cells) < 10:
        raise ValueError("Very few characters were detected. Try taking a clearer photo in bright, even light.")

    cap_h = float(np.median(cap_heights)) if cap_heights else (45.0 * s)
    x_height = float(np.median(x_heights)) if x_heights else (cap_h * 0.62)
    x_height = max(cap_h * 0.45, min(cap_h * 0.85, x_height))
    xh_ratio = x_height / cap_h
    avg_char_w = float(np.median(lower_widths)) / cap_h if lower_widths else 0.55
    avg_char_w = max(0.38, min(0.85, avg_char_w))
    natural_slant = float(np.median(slant_samples)) if slant_samples else 0.0
    natural_slant = max(-14.0, min(14.0, natural_slant))
    median_stroke_px = float(np.median(stroke_diams)) if stroke_diams else (cap_h * 0.115)
    norm_stroke_w = round(max(0.085, min(0.165, median_stroke_px / cap_h)), 4)

    # PASS 2: Auto-straighten, equalize stroke thickness across all 120 glyphs, and build uniform B-spline contours
    upscale = 4
    target_sw_hi = median_stroke_px * upscale
    roi_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    glyphs = {}
    preview_masks = {}

    for slot_key, (clean_1x, ink_diff, cell_low, bx, by, bw, bh) in raw_cells.items():
        bch = _base_char(slot_key)
        rot_deg = 0.0
        if bch in tilt_fix_set and bh >= int(12 * s):
            ch_tilt = _measure_vertical_tilt(clean_1x)
            if ch_tilt is not None:
                excess = ch_tilt - natural_slant
                if 3.8 < abs(excess) <= 24.0:
                    rot_deg = excess * 0.85
        elif bch in ("-", "=", "_"):
            bar_tilt = _measure_horizontal_tilt(clean_1x)
            if bar_tilt is not None and 3.5 < abs(bar_tilt) <= 24.0:
                rot_deg = -bar_tilt * 0.85

        c_patch, d_patch = _crop_and_deskew_glyph(clean_1x, ink_diff, bx, by, bw, bh, rot_deg=rot_deg)

        roi_1x = cv2.dilate(c_patch, roi_kernel, iterations=1)
        soft_1x = np.clip(
            (d_patch.astype(np.float32) - (cell_low * 0.34)) / max(10.0, cell_low * 0.80),
            0.0,
            1.0,
        )
        soft_1x = np.where(roi_1x > 0, soft_1x, 0.0)
        soft_1x = np.where(c_patch > 0, np.maximum(soft_1x, 0.90), soft_1x)

        soft_hi = cv2.resize(soft_1x, (0, 0), fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC)
        soft_hi = cv2.GaussianBlur(soft_hi, (5, 5), 1.05)
        hi = (soft_hi >= 0.48).astype(np.uint8) * 255
        hi = _normalize_hi_stroke_width(hi, target_sw_hi, bch)

        contours, _ = cv2.findContours(hi, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        valid_contours = [cnt for cnt in contours if cv2.contourArea(cnt) >= 22]
        if not valid_contours:
            continue

        all_pts = np.vstack(valid_contours)
        bx_hi, by_hi, bw_hi, bh_hi = cv2.boundingRect(all_pts)

        pad_p = 8
        py1 = max(0, by_hi - pad_p)
        py2 = min(hi.shape[0], by_hi + bh_hi + pad_p)
        px1 = max(0, bx_hi - pad_p)
        px2 = min(hi.shape[1], bx_hi + bw_hi + pad_p)
        preview_masks[slot_key] = hi[py1:py2, px1:px2]

        raw_h_norm = (bh_hi / float(upscale)) / cap_h
        size_fix = 1.0
        if (bch.isascii() and bch.isupper()) or bch.isdigit():
            if raw_h_norm < 0.70:
                size_fix = 0.78 / max(raw_h_norm, 0.25)
            elif raw_h_norm > 1.35:
                size_fix = 1.24 / raw_h_norm
        elif bch in x_height_set:
            if raw_h_norm < xh_ratio * 0.66:
                size_fix = (xh_ratio * 0.76) / max(raw_h_norm, 0.20)
            elif raw_h_norm > xh_ratio * 1.40:
                size_fix = (xh_ratio * 1.26) / raw_h_norm
        elif bch == ",":
            if raw_h_norm > 0.44:
                size_fix = 0.42 / raw_h_norm
        elif bch == ".":
            if raw_h_norm > 0.22:
                size_fix = 0.20 / raw_h_norm
        elif bch == "°":
            if raw_h_norm > 0.34:
                size_fix = 0.30 / raw_h_norm

        cap_h_hi = (cap_h * upscale) / size_fix

        own_top_hi = float(by_hi)
        own_bot_hi = float(by_hi + bh_hi)
        own_mid_hi = float(by_hi + bh_hi * 0.5)

        if bch == ",":
            ref_base_hi = own_bot_hi - (0.16 * cap_h_hi)
        elif bch in (";", "β"):
            ref_base_hi = own_bot_hi - (0.14 * cap_h_hi)
        elif bch == "_":
            ref_base_hi = own_top_hi
        elif bch in bowl_descender_set:
            ref_base_hi = own_top_hi + (xh_ratio * cap_h_hi)
        elif bch == "y":
            ref_base_hi = own_top_hi + (1.12 * xh_ratio * cap_h_hi)
        elif bch == "j":
            main_cnt = max(valid_contours, key=cv2.contourArea)
            _, sy_hi, _, _ = cv2.boundingRect(main_cnt)
            if sy_hi > by_hi + int(4 * upscale):
                ref_base_hi = float(sy_hi) + (xh_ratio * cap_h_hi)
            else:
                ref_base_hi = own_top_hi + (0.92 * cap_h_hi)
        elif bch == "f" and raw_h_norm > 1.22:
            ref_base_hi = own_top_hi + (1.06 * cap_h_hi)
        elif bch in center_symbol_set:
            ref_base_hi = own_mid_hi + (0.48 * xh_ratio * cap_h_hi)
        elif bch in full_center_punct:
            ref_base_hi = own_mid_hi + (0.46 * cap_h_hi)
        elif bch in quote_set:
            ref_base_hi = own_top_hi + (0.98 * cap_h_hi)
        else:
            ref_base_hi = own_bot_hi

        paths = []
        for cnt in valid_contours:
            smoothed = _taubin_smooth_contour(cnt, iterations=6)
            resampled = _resample_closed_contour(smoothed, step_px=5.2, min_pts=10, max_pts=72)
            if len(resampled) < 3:
                continue

            pts = []
            for p in resampled:
                px = (float(p[0]) - bx_hi) / cap_h_hi
                py = (ref_base_hi - float(p[1])) / cap_h_hi
                pts.append([round(px, 4), round(py, 4)])
            paths.append(pts)

        if paths:
            left_p, right_p = _compute_optical_profiles(paths, num_bands=5)
            glyphs[slot_key] = {
                "width": round(bw_hi / cap_h_hi, 4),
                "left_p": left_p,
                "right_p": right_p,
                "paths": paths,
            }

    os.makedirs(profiles_dir, exist_ok=True)
    safe_name = "".join(c for c in profile_name if c.isalnum() or c in (" ", "_", "-")).strip() or "My_Handwriting"
    save_path = os.path.join(profiles_dir, f"{safe_name}.json")

    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "name": safe_name,
                "stroke_width": norm_stroke_w,
                "x_height_ratio": round(xh_ratio, 4),
                "avg_char_width": round(avg_char_w, 4),
                "natural_slant": round(natural_slant, 2),
                "glyphs": glyphs,
            },
            f,
        )

    preview_png = _build_profile_preview(preview_masks)
    return safe_name, len(glyphs), preview_png


def _deskew_sheet_img(img):
    """Detects and corrects slight phone-photo tilt on ruled assignment sheets so lines stay dead-level."""
    if img is None or img.ndim < 2:
        return img

    h, w = img.shape[:2]
    min_ch = np.min(img, axis=2) if img.ndim == 3 else img

    v_k = max(9, int(h * 0.008) | 1)
    bh_horiz = cv2.morphologyEx(
        min_ch, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_k))
    )
    thresh_h = max(8, int(np.percentile(bh_horiz, 97) * 0.38))
    h_mask = (bh_horiz >= thresh_h).astype(np.uint8) * 255
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(25, w // 24), 1))
    h_clean = cv2.morphologyEx(h_mask, cv2.MORPH_OPEN, h_kernel)

    lines = cv2.HoughLinesP(
        h_clean,
        rho=1,
        theta=np.pi / 720.0,
        threshold=max(40, w // 12),
        minLineLength=max(80, w // 5),
        maxLineGap=max(12, w // 40),
    )

    if lines is None:
        return img

    arr_lines = np.asarray(lines)
    if arr_lines.size < 4 or (arr_lines.size % 4) != 0:
        return img
    flat_lines = arr_lines.reshape(-1, 4)

    angles = []
    for i in range(flat_lines.shape[0]):
        x1 = int(flat_lines[i, 0])
        y1 = int(flat_lines[i, 1])
        x2 = int(flat_lines[i, 2])
        y2 = int(flat_lines[i, 3])
        if abs(x2 - x1) < w * 0.18:
            continue
        if x2 < x1:
            x1, y1, x2, y2 = x2, y2, x1, y1
        ang = math.degrees(math.atan2(y2 - y1, x2 - x1))
        if -4.0 <= ang <= 4.0:
            angles.append(ang)

    if len(angles) < 3:
        return img

    median_angle = float(np.median(angles))
    if abs(median_angle) < 0.08:
        return img

    rot_mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), median_angle, 1.0)
    return cv2.warpAffine(
        img,
        rot_mat,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def deskew_sheet_bytes(image_bytes):
    """Returns PNG bytes of the auto-straightened assignment sheet so text aligns dead-on from left to right."""
    arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return image_bytes
    straight = _deskew_sheet_img(img)
    ok, buf = cv2.imencode(".png", straight)
    return buf.tobytes() if ok else image_bytes


def detect_sheet_layout(image_bytes):
    """Auto-straightens an uploaded ruled sheet, counts every writing line, and locates the left margin."""
    arr = np.frombuffer(image_bytes, np.uint8)
    raw_img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if raw_img is None:
        return 38.0, 28.0, 8.0, []

    img = _deskew_sheet_img(raw_img)
    h, w = img.shape[:2]
    min_ch = np.min(img, axis=2)

    v_k = max(9, int(h * 0.008) | 1)
    bh_horiz = cv2.morphologyEx(
        min_ch, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_k))
    )
    thresh_h = max(8, int(np.percentile(bh_horiz, 97) * 0.35))
    h_mask = (bh_horiz >= thresh_h).astype(np.uint8) * 255

    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, w // 14), 1))
    h_clean = cv2.morphologyEx(h_mask, cv2.MORPH_OPEN, h_kernel)

    x_a, x_b = int(w * 0.22), int(w * 0.92)
    span_w = x_b - x_a
    row_strength = np.sum(h_clean[:, x_a:x_b] > 0, axis=1)

    raw_y = []
    in_run = False
    start_y = 0
    for y in range(int(h * 0.04), int(h * 0.97)):
        if row_strength[y] > span_w * 0.25:
            if not in_run:
                in_run = True
                start_y = y
        else:
            if in_run:
                in_run = False
                raw_y.append((start_y + y - 1) / 2.0)

    top_margin_mm = 38.0
    line_spacing_mm = 8.0
    writing_lines_mm = []

    if len(raw_y) >= 5:
        diffs = np.diff(raw_y)
        valid_diffs = [d for d in diffs if (h * 0.016) < d < (h * 0.055)]
        if valid_diffs:
            median_gap_px = float(np.median(valid_diffs))
            line_spacing_mm = round((median_gap_px / h) * PAGE_H_MM, 1)

            clusters = []
            for y in raw_y:
                if clusters and (y - clusters[-1][-1]) < median_gap_px * 0.55:
                    clusters[-1].append(y)
                else:
                    clusters.append([y])

            line_pts = [(c[-1], len(c) >= 2) for c in clusters]

            regular_lines = []
            has_top_header_line = False
            for y_val, is_double in line_pts:
                if not regular_lines:
                    regular_lines.append(y_val)
                    has_top_header_line = is_double
                    continue
                gap = y_val - regular_lines[-1]
                if abs(gap - median_gap_px) <= median_gap_px * 0.30:
                    regular_lines.append(y_val)
                elif abs(gap - 2.0 * median_gap_px) <= median_gap_px * 0.35:
                    regular_lines.append((regular_lines[-1] + y_val) / 2.0)
                    regular_lines.append(y_val)
                elif len(regular_lines) == 1 and gap > median_gap_px * 0.65:
                    regular_lines = [y_val]
                    has_top_header_line = is_double

            if len(regular_lines) >= 4:
                first_writing_idx = 1 if (has_top_header_line or regular_lines[0] < h * 0.16) else 0
                writing_lines_px = regular_lines[first_writing_idx:]
                writing_lines_mm = [round((y / h) * PAGE_H_MM, 2) for y in writing_lines_px]
                top_margin_mm = round(
                    writing_lines_mm[1] if len(writing_lines_mm) > 1 else writing_lines_mm[0], 1
                )

    h_k = max(9, int(w * 0.010) | 1)
    bh_vert = cv2.morphologyEx(
        min_ch, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (h_k, 1))
    )
    thresh_v = max(8, int(np.percentile(bh_vert, 97) * 0.35))
    v_mask = (bh_vert >= thresh_v).astype(np.uint8) * 255
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(40, h // 10)))
    v_clean = cv2.morphologyEx(v_mask, cv2.MORPH_OPEN, v_kernel)

    search_x1 = int(w * 0.08)
    search_x2 = int(w * 0.28)
    col_strength = np.sum(v_clean[int(h * 0.10) : int(h * 0.90), search_x1:search_x2] > 0, axis=0)

    left_margin_mm = 28.0
    if col_strength.size > 0 and np.max(col_strength) > h * 0.22:
        strong_cols = np.where(col_strength > np.max(col_strength) * 0.65)[0]
        rightmost_x = search_x1 + int(strong_cols[-1])
        left_margin_mm = round(((rightmost_x / w) * PAGE_W_MM) + 1.5, 1)

    return top_margin_mm, left_margin_mm, line_spacing_mm, writing_lines_mm


def render_alignment_preview(image_bytes, all_writing_lines_mm, start_line_num, left_margin_mm, vertical_nudge_mm=0.0):
    """Draws the detected writing lines and left margin on the straightened sheet for instant verification."""
    arr = np.frombuffer(image_bytes, np.uint8)
    raw_img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if raw_img is None:
        return None

    img = _deskew_sheet_img(raw_img)
    h, w = img.shape[:2]
    scale = min(1.0, 720.0 / max(h, w))
    vis = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    vh, vw = vis.shape[:2]

    lx = int((left_margin_mm / PAGE_W_MM) * vw)
    cv2.line(vis, (lx, 0), (lx, vh), (55, 65, 225), 2)

    start_idx = max(0, int(start_line_num) - 1)
    for idx, y_mm in enumerate(all_writing_lines_mm):
        ly = int(((y_mm + vertical_nudge_mm) / PAGE_H_MM) * vh)
        if idx < start_idx:
            cv2.line(vis, (lx, ly), (vw - 12, ly), (150, 165, 180), 1)
        elif idx == start_idx:
            cv2.line(vis, (lx, ly), (vw - 12, ly), (34, 175, 85), 2)
            cv2.putText(
                vis,
                f"START (Line {start_line_num})",
                (lx + 6, max(16, ly - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (20, 145, 65),
                2,
                cv2.LINE_AA,
            )
        else:
            cv2.line(vis, (lx, ly), (vw - 12, ly), (60, 185, 100), 1)

    ok, buf = cv2.imencode(".png", vis)
    return buf.tobytes() if ok else None