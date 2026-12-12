"""r1_geometry.py -- views used by the R1 evaluation, on top of symmetry_metrics (imported, not retyped).

C4/D2 views (identity, hflip, vflip, rot90, rot180, rot270) come from symmetry_metrics.IMT/box_t, the
exact transforms of round 1. Arbitrary angles ("deg15", "degm30", ...) rotate about the image centre by
the given angle (positive = counter-clockwise, OpenCV convention) on an EXPANDED canvas, so no image
content is cropped; uncovered pixels are zero, as in the training-time 'rand' arm. A ground-truth box is
refit after rotation with the 'ellipse' rule: the axis-aligned box of the rotated ellipse inscribed in the
original box. For multiples of 90 degrees the rule reduces exactly to the round-1 box transport.
"""
import math, os
os.environ.setdefault("FIREC_ROOT", "unused-by-r1")
import numpy as np, cv2
import symmetry_metrics as SM

def _rot_matrix(W, H, deg):
    M = cv2.getRotationMatrix2D(((W - 1) / 2.0, (H - 1) / 2.0), deg, 1.0)   # pixel-centre convention
    c, s = abs(M[0, 0]), abs(M[0, 1])
    nW = int(math.ceil(H * s + W * c - 1e-9)); nH = int(math.ceil(H * c + W * s - 1e-9))
    M[0, 2] += (nW - W) / 2.0; M[1, 2] += (nH - H) / 2.0
    return M, nW, nH

def parse(view):
    if view in SM.IMT: return None
    if view.startswith("degm"): return -float(view[4:])
    if view.startswith("deg"): return float(view[3:])
    raise KeyError(view)

def apply(view, im):
    deg = parse(view)
    if deg is None: return SM.IMT[view](im)
    H, W = im.shape[:2]; M, nW, nH = _rot_matrix(W, H, deg)
    return cv2.warpAffine(im, M, (nW, nH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

def box(view, x, y, w, h, W, H):
    """YOLO-normalised box in the source frame (W x H) -> normalised box in the transformed frame."""
    deg = parse(view)
    if deg is None: return SM.box_t(view, x, y, w, h)
    M, nW, nH = _rot_matrix(W, H, deg)
    cx, cy = M @ np.array([x * W - 0.5, y * H - 0.5, 1.0]); cx += 0.5; cy += 0.5
    t = math.radians(deg); a, b = w * W / 2.0, h * H / 2.0
    ex = math.sqrt((a * math.cos(t)) ** 2 + (b * math.sin(t)) ** 2)
    ey = math.sqrt((a * math.sin(t)) ** 2 + (b * math.cos(t)) ** 2)
    return cx / nW, cy / nH, 2 * ex / nW, 2 * ey / nH

def angle_views(angles):
    return [("deg%d" % a) if a > 0 else ("degm%d" % -a) for a in angles]

# ---- crop control ("cdeg15", "cdegm30", ...): rotate as for "degXX", then crop the largest axis-aligned
# rectangle that lies entirely inside the rotated image, centred, so the input contains NO zero fill.
# GT boxes are refit with the ellipse rule, clipped to the crop, and dropped when less than half of the
# refit box survives the clip (box() returns None for a dropped box).
def _max_inscribed(w, h, deg):
    a = math.radians(deg); s, c = abs(math.sin(a)), abs(math.cos(a))
    if s < 1e-12: return float(w), float(h)
    long_, short = (w, h) if w >= h else (h, w)
    if short <= 2.0 * s * c * long_ or abs(s - c) < 1e-10:
        x = 0.5 * short; wr, hr = ((x / s, x / c) if w >= h else (x / c, x / s))
    else:
        c2 = c * c - s * s; wr, hr = (w * c - h * s) / c2, (h * c - w * s) / c2
    return wr, hr

def _crop_window(W, H, deg):
    M, nW, nH = _rot_matrix(W, H, deg); wr, hr = _max_inscribed(W, H, deg)
    x0 = int(math.ceil((nW - wr) / 2.0)); y0 = int(math.ceil((nH - hr) / 2.0))
    x1 = int(math.floor((nW + wr) / 2.0)); y1 = int(math.floor((nH + hr) / 2.0))
    return M, nW, nH, x0, y0, x1, y1

def _parse_crop(view):
    if view.startswith("cdegm"): return -float(view[5:])
    if view.startswith("cdeg"): return float(view[4:])
    return None

_apply_plain, _box_plain = apply, box

def apply(view, im):
    deg = _parse_crop(view)
    if deg is None: return _apply_plain(view, im)
    H, W = im.shape[:2]; M, nW, nH, x0, y0, x1, y1 = _crop_window(W, H, deg)
    r = cv2.warpAffine(im, M, (nW, nH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return r[y0:y1, x0:x1]

def box(view, x, y, w, h, W, H):
    deg = _parse_crop(view)
    if deg is None: return _box_plain(view, x, y, w, h, W, H)
    M, nW, nH, x0, y0, x1, y1 = _crop_window(W, H, deg)
    cx, cy, bw, bh = _box_plain("deg%d" % deg if deg > 0 else "degm%d" % -deg, x, y, w, h, W, H)
    bx0, by0, bx1, by1 = (cx - bw / 2) * nW, (cy - bh / 2) * nH, (cx + bw / 2) * nW, (cy + bh / 2) * nH
    a0 = max(bx1 - bx0, 1e-9) * max(by1 - by0, 1e-9)
    cx0, cy0, cx1, cy1 = max(bx0, x0), max(by0, y0), min(bx1, x1), min(by1, y1)
    if cx1 <= cx0 or cy1 <= cy0 or (cx1 - cx0) * (cy1 - cy0) < 0.5 * a0: return None
    Wc, Hc = x1 - x0, y1 - y0
    return ((cx0 + cx1) / 2 - x0) / Wc, ((cy0 + cy1) / 2 - y0) / Hc, (cx1 - cx0) / Wc, (cy1 - cy0) / Hc

def crop_views(angles):
    return [("cdeg%d" % a) if a > 0 else ("cdegm%d" % -a) for a in angles]
