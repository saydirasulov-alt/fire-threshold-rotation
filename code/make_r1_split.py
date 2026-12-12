"""make_r1_split.py -- leak-free R1 split (PREREG_R1). Run on the server:

    source ~/Norqobil/r1_kit/r1_env.sh
    python ~/Norqobil/r1_kit/make_r1_split.py --data ~/Norqobil/data/r1

Input  : <data>/unified/lists/{train,val}_fairbase.txt and <data>/unified/dfire/images/test (4306).
Rule   : a train/val image is removed if, against ANY D-Fire test frame,
           (a) its file SHA-256 is identical, or
           (b) under any of the 8 D4 alignments of the test frame, the 64-bit DCT pHash Hamming
               distance is <= 14 AND the Pearson correlation of the aligned 32x32 luma
               thumbnails is >= 0.95.
         Images exactly duplicated (SHA) between train and val are removed from val.
         The test set is never modified.
Output : <data>/lists/r1_train.txt, r1_val.txt (absolute paths), r1.yaml,
         <data>/lists/r1_split_manifest.json (every removal with its reason and evidence, list SHAs).
"""
import os, sys, json, hashlib, argparse, time
import numpy as np
from multiprocessing import Pool
from PIL import Image

HAM, CORR, SZ = 14, 0.95, 32

def _dct_mat(n):
    k = np.arange(n)[:, None]; x = np.arange(n)[None, :]
    m = np.cos(np.pi * (2 * x + 1) * k / (2 * n)) * np.sqrt(2.0 / n); m[0] /= np.sqrt(2.0)
    return m
D = _dct_mat(SZ)

def d4(a):
    """the 8 elements of D4 applied to a square array, with names"""
    out = []
    for k in range(4):
        r = np.rot90(a, k)
        out += [("rot%d" % (90 * k), r), ("rot%d_flip" % (90 * k), r[:, ::-1])]
    return out

def phash(thumb):
    c = D @ thumb @ D.T
    low = c[:8, :8].ravel()
    bits = low > np.median(low[1:])
    return np.packbits(bits).view(">u8")[0].astype(np.uint64)

def describe(path):
    raw = open(path, "rb").read()
    sha = hashlib.sha256(raw).hexdigest()
    try:
        im = Image.open(path); im.load()
        g = np.asarray(im.convert("L").resize((SZ, SZ), Image.LANCZOS), np.float64)
    except Exception as e:                                    # unreadable images are reported, not hidden
        return path, sha, None, str(e)
    return path, sha, g, None

def popcount64(x):
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x)
    x = x.view(np.uint8).reshape(*x.shape, 8)
    return np.unpackbits(x, axis=-1).sum(-1)

def corr(a, b):
    a = a - a.mean(); b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--train-list", default=""); ap.add_argument("--val-list", default="")
    ap.add_argument("--test-dir", default=""); ap.add_argument("--tag", default="r1")
    a = ap.parse_args()
    base = os.path.abspath(os.path.expanduser(a.data)); U = os.path.join(base, "unified")
    def rd(n, explicit):
        if explicit:      # absolute paths, one per line (fold-2 lists built by f2_setup.py)
            return [l.strip() for l in open(explicit, encoding="utf8") if l.strip()]
        return [os.path.join(base, l.strip()) for l in open(os.path.join(U, "lists", n)) if l.strip()]
    train, val = rd("train_fairbase.txt", a.train_list), rd("val_fairbase.txt", a.val_list)
    tdir = a.test_dir or os.path.join(U, "dfire", "images", "test")
    test = sorted(os.path.join(tdir, f) for f in os.listdir(tdir))
    print("train %d  val %d  test %d" % (len(train), len(val), len(test)), flush=True)
    assert len(test) == int(os.environ.get("R1_EXPECT_TEST", "4306")), "unexpected D-Fire test size"

    t0 = time.time()
    with Pool(a.workers) as pool:
        desc = dict((p, (s, g, e)) for p, s, g, e in pool.imap_unordered(describe, train + val + test, chunksize=64))
    bad = {p: e for p, (s, g, e) in desc.items() if e}
    print("hashed %d files in %.0fs; unreadable %d" % (len(desc), time.time() - t0, len(bad)), flush=True)
    if any(p in bad for p in test):
        sys.exit("ABORT: unreadable test frames: %s" % [p for p in test if p in bad][:5])

    test_sha = {}
    for p in test: test_sha.setdefault(desc[p][0], []).append(p)
    tv, tv_name, tv_thumb = [], [], []
    for p in test:
        for nm, arr in d4(desc[p][1]):
            tv.append(phash(arr)); tv_name.append((p, nm)); tv_thumb.append(arr)
    tv = np.array(tv, np.uint64)

    removed, keep = [], {"train": [], "val": []}
    train_sha = {desc[p][0] for p in train if p not in bad}
    for split, items in (("train", train), ("val", val)):
        cand = [p for p in items if p not in bad]
        for p in items:
            if p in bad: removed.append({"split": split, "path": p, "reason": "unreadable", "detail": bad[p]})
        hs = np.array([phash(desc[p][1]) for p in cand], np.uint64)
        flagged = {}
        for i0 in range(0, len(cand), 1024):
            dist = popcount64(hs[i0:i0 + 1024, None] ^ tv[None, :])
            for i, j in zip(*np.nonzero(dist <= HAM)):
                p = cand[i0 + i]; tp, nm = tv_name[j]
                c = corr(desc[p][1], tv_thumb[j])
                if c >= CORR and (p not in flagged or c > flagged[p]["corr"]):
                    flagged[p] = {"test": tp, "align": nm, "hamming": int(dist[i, j]), "corr": round(c, 4)}
        for p in cand:
            s = desc[p][0]
            if s in test_sha:
                removed.append({"split": split, "path": p, "reason": "exact_sha_test", "test": test_sha[s]})
            elif p in flagged:
                removed.append(dict(split=split, path=p, reason="near_dup_test", **flagged[p]))
            elif split == "val" and s in train_sha:
                removed.append({"split": split, "path": p, "reason": "exact_sha_train_val"})
            else:
                keep[split].append(p)
        print("%s: kept %d of %d" % (split, len(keep[split]), len(items)), flush=True)

    L = os.path.join(base, "lists"); os.makedirs(L, exist_ok=True); T = a.tag
    shas = {}
    for split in ("train", "val"):
        f = os.path.join(L, "%s_%s.txt" % (T, split))
        open(f, "w", newline="\n").write("\n".join(keep[split]) + "\n")
        shas[split] = hashlib.sha256(open(f, "rb").read()).hexdigest()
    open(os.path.join(L, "%s.yaml" % T), "w").write(
        "# R1 leak-free split (make_r1_split.py). Do not edit; train_r1.py checks list SHAs.\n"
        "path: %s\ntrain: %s\nval: %s\nnames:\n  0: smoke\n  1: fire\n"
        % (U, os.path.join(L, "%s_train.txt" % T), os.path.join(L, "%s_val.txt" % T)))
    cnt = {}
    for r in removed: cnt[(r["split"], r["reason"])] = cnt.get((r["split"], r["reason"]), 0) + 1
    test_hit = {t for r in removed if r["reason"] == "exact_sha_test" for t in r["test"]}
    test_near = {r["test"] for r in removed if r["reason"] == "near_dup_test"}
    man = {"rule": {"phash": "DCT 32x32 -> 8x8, median of AC terms, D4 alignments of test frame",
                    "hamming_max": HAM, "luma_corr_min": CORR, "thumb": SZ},
           "inputs": {"train": len(train), "val": len(val), "test": len(test)},
           "kept": {k: len(v) for k, v in keep.items()},
           "removed_counts": {"%s/%s" % k: v for k, v in sorted(cnt.items())},
           "test_frames_with_exact_copy_in_trainval": len(test_hit),
           "test_frames_with_near_dup_in_trainval": len(test_near),
           "list_sha256": shas, "removed": removed}
    man["test_dir"] = tdir; man["tag"] = T
    json.dump(man, open(os.path.join(L, "%s_split_manifest.json" % T), "w"), indent=1)
    print(json.dumps({k: man[k] for k in man if k != "removed"}, indent=1))
    print("SPLIT_DONE")

if __name__ == "__main__":
    main()
