#!/usr/bin/env python3
"""measure_handwriting.py — geometry-only measurements for a handwriting photo.

Only Pillow + numpy are required.  The numbers are *proxies* measured on a
small, contrast-normalised copy of the photo, not forensic measurements.

Usage:
    python measure_handwriting.py photo1.png [photo2.png ...] [--rule-mm 8] [--pretty]

Key outputs per photo:
  ruling.lines_y              detected ruled-line rows (if any)
  ruling.spacing_px           median distance between ruled lines
  text_bands[]                one entry per detected handwriting line
      bbox_px                 [x0, y0, x1, y1] in the analysis image
      height_in_rules         bbox height / ruled-line spacing
      baseline_slope_deg_image_coords   OLS slope of ink pixels, image coords
                                          (positive = descends to the right on screen)
      slope_deg_colmedian     same trend from per-column median y (robust cross-check)
      shear_slant_deg         best "straightening" shear angle, ~0 = upright
      stroke_width_proxy_px   ~2 x mean erosion depth of the ink mask
  pooled.shear_slant_deg      slant estimate over all detected lines

Always look at the photo yourself as well.  Detection can be confused by
shadows, binding holes, doodles, printed decoration, etc.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import deque

import numpy as np
from PIL import Image, ImageFilter, ImageOps


def moving_average(x: np.ndarray, k: int) -> np.ndarray:
    k = max(1, int(k))
    pad = k // 2
    xp = np.pad(x, (pad, pad), mode="edge")
    return np.convolve(xp, np.ones(k) / k, mode="valid")[: len(x)]


def detect_ruling_lines(a: np.ndarray) -> dict:
    """Find long horizontal printed rules from a text-poor right-hand strip."""
    h, w = a.shape
    candidates = []
    for f0, f1 in ((0.945, 0.990), (0.935, 0.980), (0.020, 0.060)):
        x0, x1 = int(w * f0), int(w * f1)
        if x1 - x0 < 8 or x1 > w:
            continue
        prof = a[:, x0:x1].mean(axis=1)
        if len(prof) < 20:
            continue
        base = moving_average(prof, 41)
        dip = base - prof
        peaks = []
        for y in range(4, h - 4):
            if dip[y] > 2.0 and dip[y] >= dip[max(0, y - 4) : min(h, y + 5)].max():
                # non-max suppression: if adjacent row is higher, skip
                if y > 0 and dip[y] < dip[y - 1]:
                    continue
                peaks.append((int(y), round(float(dip[y]), 1)))
        if len(peaks) >= 2:
            candidates = peaks
            break
    if len(peaks := [p[0] for p in candidates]) >= 2:
        diffs = np.diff(np.array(peaks, dtype=float))
        good = diffs[(diffs >= 25) & (diffs <= 280)]
        if len(good):
            spacing = float(np.median(good))
            rng = [float(np.min(good)), float(np.max(good))]
        else:
            spacing = float(np.median(diffs)) if len(diffs) else None
            rng = [float(np.min(diffs)), float(np.max(diffs))] if len(diffs) else None
        return {
            "lines_y": peaks,
            "spacing_px": None if spacing is None else round(spacing, 2),
            "spacing_range_px": None if rng is None else [round(rng[0], 2), round(rng[1], 2)],
            "note": "auto: dark horizontal dips in a margin strip; verify visually",
        }
    return {"lines_y": [], "spacing_px": None, "spacing_range_px": None, "note": "no regular ruled lines auto-detected"}


def label_components(mask: np.ndarray):
    """8-connected components (pure numpy + BFS; no scipy needed)."""
    h, w = mask.shape
    lab = np.zeros((h, w), dtype=np.int32)
    comps = []
    cur = 0
    for y0 in range(h):
        cols = np.where(mask[y0] & (lab[y0] == 0))[0]
        for x0 in cols:
            x0 = int(x0)
            if lab[y0, x0]:
                continue
            cur += 1
            q = deque([(y0, x0)])
            lab[y0, x0] = cur
            minx = maxx = x0
            miny = maxy = y0
            area = 0
            while q:
                y, x = q.popleft()
                area += 1
                if x < minx:
                    minx = x
                if x > maxx:
                    maxx = x
                if y < miny:
                    miny = y
                if y > maxy:
                    maxy = y
                for dy in (-1, 0, 1):
                    ny = y + dy
                    if ny < 0 or ny >= h:
                        continue
                    for dx in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        nx = x + dx
                        if 0 <= nx < w and mask[ny, nx] and lab[ny, nx] == 0:
                            lab[ny, nx] = cur
                            q.append((ny, nx))
            comps.append({"id": cur, "area": area, "x0": minx, "x1": maxx, "y0": miny, "y1": maxy})
    return lab, comps


def is_text_like(c: dict, w: int, h: int) -> bool:
    """Drop frame/border shadows, ruled-line fragments and specks."""
    bw, bh = c["x1"] - c["x0"] + 1, c["y1"] - c["y0"] + 1
    if c["area"] < 35 or bh < 6 or bw < 5:
        return False
    if c["x0"] <= 0 or c["y0"] <= 0 or c["x1"] >= w - 1 or c["y1"] >= h - 1:
        return False
    if bh <= 4 and bw >= 25:          # long thin horizontal fragment (rule line)
        return False
    if bw / max(bh, 1) > 18:          # extremely flat streak
        return False
    return True


def stroke_width_proxy(mask: np.ndarray):
    """Mean ink-mask 'depth' from repeated 4-neighbour erosion x 2 (px)."""
    if not mask.any():
        return None, None
    m = mask.copy()
    depth = np.zeros(m.shape, dtype=np.int16)
    d = 0
    while m.any():
        d += 1
        depth[m] = d
        e = m.copy()
        e[1:, :] &= m[:-1, :]
        e[:-1, :] &= m[1:, :]
        e[:, 1:] &= m[:, :-1]
        e[:, :-1] &= m[:, 1:]
        e[0, :] = False
        e[-1, :] = False
        e[:, 0] = False
        e[:, -1] = False
        m = e
    mean_depth = float(depth[mask].mean())
    return round(2.0 * mean_depth, 2), d


def shear_slant(mask: np.ndarray):
    """Angle that makes the vertical projection feel most 'peaky'.  0 = upright."""
    ys, xs = np.where(mask)
    if len(xs) < 100:
        return None
    x = xs.astype(np.float64)
    y = ys.astype(np.float64)
    yc = (y.min() + y.max()) / 2.0
    best_deg, best_score = 0.0, -1.0
    for deg in np.arange(-24.0, 24.001, 0.5):
        t = math.tan(math.radians(float(deg)))
        xp = x + (y - yc) * t
        xp = xp - xp.min()
        hist = np.bincount(np.rint(xp).astype(np.int64))
        score = float(np.sum(hist.astype(np.float64) ** 2))
        if score > best_score:
            best_score = score
            best_deg = float(deg)
    return round(best_deg, 2)


def analyse(path: str, args) -> dict:
    original = Image.open(path)
    orig_w, orig_h = original.size
    im = ImageOps.exif_transpose(original).convert("L")
    resized = False
    if max(im.size) > args.max_dim:
        scale = args.max_dim / max(im.size)
        im = im.resize((max(1, int(round(im.width * scale))), max(1, int(round(im.height * scale)))), Image.LANCZOS)
        resized = True
    a = np.asarray(im, dtype=np.float64)
    h, w = a.shape

    radius = args.bg_radius if args.bg_radius > 0 else max(8, min(30, int(min(h, w) / 12)))
    bg = np.asarray(im.filter(ImageFilter.GaussianBlur(radius)), dtype=np.float64)
    diff = bg - a
    mask = (diff > args.ink_threshold) & (a < args.dark_threshold)

    # optional trims (e.g. spiral binding, dark margins)
    if args.trim_left_frac > 0:
        mask[:, : int(w * args.trim_left_frac)] = False
    if args.trim_right_frac > 0:
        mask[:, w - int(w * args.trim_right_frac) :] = False
    if args.trim_top_frac > 0:
        mask[: int(h * args.trim_top_frac), :] = False
    if args.trim_bottom_frac > 0:
        mask[h - int(h * args.trim_bottom_frac) :, :] = False

    lab, comps = label_components(mask)
    keep_ids = [c["id"] for c in comps if is_text_like(c, w, h)]
    textlike = np.isin(lab, keep_ids) if keep_ids else np.zeros_like(mask)

    ruling = detect_ruling_lines(a)
    if args.rule_spacing_px is not None:
        ruling["spacing_px"] = float(args.rule_spacing_px)
        ruling["spacing_range_px"] = None
        ruling["note"] = "spacing supplied by --rule-spacing-px (manual)"
    spacing = ruling.get("spacing_px")

    # group rows into text bands
    rows = np.where(textlike.any(axis=1))[0]
    bands = []
    if len(rows):
        groups = []
        s = pr = int(rows[0])
        for y in rows[1:]:
            y = int(y)
            if y - pr > 5:
                groups.append((s, pr))
                s = y
            pr = y
        groups.append((s, pr))
        total = float(textlike.sum())
        for y0, y1 in groups:
            n = int(textlike[y0 : y1 + 1].sum())
            if n >= max(120, 0.05 * total) and (y1 - y0 + 1) >= 10:
                bands.append((y0, y1))

    lines_out = []
    pooled_mask = np.zeros_like(textlike)
    for y0, y1 in bands:
        sel = textlike[y0 : y1 + 1]
        yy, xx = np.where(sel)
        X = xx.astype(np.float64)
        Y = yy.astype(np.float64) + y0
        bx0, bx1 = int(xx.min()), int(xx.max())
        by0, by1 = int(yy.min()) + y0, int(yy.max()) + y0
        bw, bh = bx1 - bx0 + 1, by1 - by0 + 1

        slope = float(np.polyfit(X, Y, 1)[0]) if len(X) > 2 and X.std() > 0 else 0.0
        percol = {}
        for x, y in zip(xx.tolist(), yy.tolist()):
            percol.setdefault(x, []).append(y)
        xs_s = sorted(percol)
        colmed = np.array([np.median(percol[k]) for k in xs_s], dtype=np.float64) + y0
        slope_med = float(np.polyfit(np.array(xs_s, dtype=np.float64), colmed, 1)[0]) if len(xs_s) > 1 else 0.0

        sub = np.zeros((by1 - by0 + 1, bw), dtype=bool)
        sub[yy - (by0 - y0), xx - (bx0)] = True
        sw, maxdepth = stroke_width_proxy(sub)
        sub_slant = shear_slant(sub)

        pooled_mask[by0 : by1 + 1, bx0 : bx1 + 1] |= sub
        rec = {
            "bbox_px_xyxy": [bx0, by0, bx1, by1],
            "width_px": bw,
            "height_px": bh,
            "ink_px": int(len(X)),
            "baseline_slope_deg_image_coords": round(math.degrees(math.atan(slope)), 2),
            "slope_deg_colmedian": round(math.degrees(math.atan(slope_med)), 2),
            "shear_slant_deg": sub_slant,
            "stroke_width_proxy_px": sw,
            "stroke_width_max_erosion_depth": maxdepth,
        }
        if spacing:
            rec["width_in_rules"] = round(bw / spacing, 2)
            rec["height_in_rules"] = round(bh / spacing, 2)
            if sw is not None:
                rec["stroke_width_in_rules"] = round(sw / spacing, 4)
        lines_out.append(rec)

    sw_all, _ = stroke_width_proxy(pooled_mask)
    pooled = {
        "shear_slant_deg": shear_slant(pooled_mask) if pooled_mask.any() else None,
        "stroke_width_proxy_px": sw_all,
    }
    if spacing and sw_all is not None:
        pooled["stroke_width_in_rules"] = round(sw_all / spacing, 4)

    out = {
        "file": path,
        "original_size_px": [orig_w, orig_h],
        "analysis_size_px": [w, h],
        "resized_for_analysis": resized,
        "settings": {
            "ink_threshold": args.ink_threshold,
            "dark_threshold": args.dark_threshold,
            "bg_radius": radius,
            "trim_left_frac": args.trim_left_frac,
            "trim_right_frac": args.trim_right_frac,
            "trim_top_frac": args.trim_top_frac,
            "trim_bottom_frac": args.trim_bottom_frac,
        },
        "ruling": ruling,
        "text_bands": lines_out,
        "pooled": pooled,
    }
    if args.rule_mm and spacing:
        px_per_mm = spacing / args.rule_mm
        out["assumed_ruling_spacing_mm"] = args.rule_mm
        out["estimated_px_per_mm"] = round(px_per_mm, 3)
        for rec in lines_out:
            rec["width_mm_est"] = round(rec["width_px"] / px_per_mm, 1)
            rec["height_mm_est"] = round(rec["height_px"] / px_per_mm, 1)
            if rec.get("stroke_width_proxy_px") is not None:
                rec["stroke_width_mm_est"] = round(rec["stroke_width_proxy_px"] / px_per_mm, 2)
        if sw_all is not None:
            pooled["stroke_width_mm_est"] = round(sw_all / px_per_mm, 2)
    return out


def main(argv=None):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="Geometry-only measurements for a handwriting photo (Pillow + numpy only).")
    ap.add_argument("images", nargs="+", help="path(s) to handwriting photos")
    ap.add_argument("--max-dim", type=int, default=1800, help="downscale photos so max(H,W) <= this (default 1800)")
    ap.add_argument("--ink-threshold", type=float, default=35.0, help="local contrast threshold (bg - gray) for ink (default 35)")
    ap.add_argument("--dark-threshold", type=float, default=165.0, help="absolute gray must be below this to count as ink (default 165)")
    ap.add_argument("--bg-radius", type=int, default=0, help="Gaussian radius for background; 0 = auto")
    ap.add_argument("--rule-spacing-px", type=float, default=None, help="override auto-detected ruled-line spacing")
    ap.add_argument("--rule-mm", type=float, default=None, help="if assuming each ruled-line gap is this many mm (e.g. 8), add mm estimates")
    ap.add_argument("--trim-left-frac", type=float, default=0.0, help="ignore this fraction from the left edge (e.g. 0.09 for spiral binding)")
    ap.add_argument("--trim-right-frac", type=float, default=0.0)
    ap.add_argument("--trim-top-frac", type=float, default=0.0)
    ap.add_argument("--trim-bottom-frac", type=float, default=0.0)
    ap.add_argument("--pretty", action="store_true", help="indent JSON")
    args = ap.parse_args(argv)

    outputs = []
    for path in args.images:
        try:
            outputs.append(analyse(path, args))
        except Exception as exc:  # keep going for other photos; report the failure explicitly
            outputs.append({"file": path, "error": f"{type(exc).__name__}: {exc}"})
    print(json.dumps(outputs, ensure_ascii=False, indent=2 if args.pretty else None))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
