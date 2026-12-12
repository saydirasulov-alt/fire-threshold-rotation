"""dfs_setup.py -- prepare DFS as the external test set (PREREG_R1 Amendment 5). Run on THIS PC:

    conda activate fire
    python r1_kit\\dfs_setup.py C:\\path\\to\\DFS_download   (a folder or a .zip; searched recursively)

1. Collects every image with a same-stem VOC .xml; converts to YOLO labels (smoke 0, fire 1; 'other' dropped).
2. Rebuilds the fold-1 R1 train+val lists from train/val_fairbase.txt minus the R1 manifest removals.
3. Test-side de-duplication with the make_r1_split.py rule; removed DFS images are listed, not copied.
4. Writes data/external/dfs/{images,labels}/test and data/external/dfs/dfs_manifest.json.
"""
import glob, hashlib, json, os, shutil, sys, zipfile, time
import xml.etree.ElementTree as ET
import numpy as np
from multiprocessing import Pool
KIT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, KIT)
import make_r1_split as MS
FE = "<ROOT>"; U = FE + "/data/unified"; OUT = FE + "/data/external/dfs"
MAP = {"smoke": 0, "fire": 1}

def main():
    src = sys.argv[1] if len(sys.argv) > 1 else FE + "/data/external/DFS_download"
    if src.lower().endswith(".zip"):
        dst = os.path.splitext(src)[0]; os.makedirs(dst, exist_ok=True)
        print("extracting", src, flush=True); zipfile.ZipFile(src).extractall(dst); src = dst
    xmls = {os.path.splitext(os.path.basename(p))[0]: p for p in glob.glob(src + "/**/*.xml", recursive=True)}
    imgs = {}
    for ext in ("jpg", "jpeg", "png", "JPG", "JPEG", "PNG"):
        for p in glob.glob(src + "/**/*." + ext, recursive=True): imgs.setdefault(os.path.splitext(os.path.basename(p))[0], p)
    stems = sorted(set(xmls) & set(imgs))
    print("DFS: %d images, %d xml, %d paired" % (len(imgs), len(xmls), len(stems)), flush=True)
    if len(stems) < 9000: print("WARNING: fewer than 9000 paired images (expected 9462)")
    conv, ncls, nother, neg = {}, {"smoke": 0, "fire": 0}, 0, 0
    for st in stems:
        r = ET.parse(xmls[st]).getroot(); W = float(r.find("size/width").text); H = float(r.find("size/height").text)
        lines = []
        for o in r.findall("object"):
            nm = o.find("name").text.strip().lower()
            if nm not in MAP: nother += nm == "other"; continue
            b = o.find("bndbox"); x1, y1, x2, y2 = [float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax")]
            x1, x2 = max(0, min(x1, x2)), min(W, max(x1, x2)); y1, y2 = max(0, min(y1, y2)), min(H, max(y1, y2))
            if x2 - x1 < 1 or y2 - y1 < 1: continue
            lines.append("%d %.6f %.6f %.6f %.6f" % (MAP[nm], (x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H)); ncls[nm] += 1
        conv[st] = lines; neg += not lines
    print("boxes: %s, 'other' dropped %d, negative frames %d" % (ncls, nother, neg), flush=True)
    # fold-1 train+val as trained: fairbase lists minus the R1 removals (manifest paths are server paths)
    man = json.load(open(FE + "/results/server_r1/r1_split_manifest.json"))
    gone = {p.split("/unified/", 1)[1] for p in (r["path"] for r in man["removed"])}
    tv = []
    for n in ("train_fairbase.txt", "val_fairbase.txt"):
        for l in open(U + "/" + n, encoding="utf8"):
            p = l.strip().replace("\\", "/")
            if p and p.split("/unified/", 1)[1] not in gone: tv.append(p)
    print("fold-1 train+val (as trained): %d (expected %d)" % (len(tv), man["kept"]["train"] + man["kept"]["val"]), flush=True)
    t0 = time.time()
    with Pool(8) as pool:
        D = dict((p, (s, g, e)) for p, s, g, e in pool.imap_unordered(MS.describe, tv + [imgs[s] for s in stems], chunksize=64))
    print("hashed %d in %.0fs" % (len(D), time.time() - t0), flush=True)
    tv_ok = [p for p in tv if D[p][1] is not None]
    tv_sha = {D[p][0] for p in tv_ok}
    th = np.array([MS.phash(D[p][1]) for p in tv_ok], np.uint64)
    removed, keep, best = [], [], {}
    ok = [st for st in stems if D[imgs[st]][1] is not None]
    for st in stems:
        if D[imgs[st]][1] is None: removed.append(dict(stem=st, reason="unreadable"))
    vh, vname, vthumb = [], [], []
    for st in ok:
        for nm, arr in MS.d4(D[imgs[st]][1]):
            vh.append(MS.phash(arr)); vname.append((st, nm)); vthumb.append(arr)
    vh = np.array(vh, np.uint64)
    for i0 in range(0, len(tv_ok), 256):          # blockwise Hamming, as in make_r1_split.py
        dist = MS.popcount64(th[i0:i0 + 256, None] ^ vh[None, :])
        for i, j in zip(*np.nonzero(dist <= MS.HAM)):
            st, nm = vname[j]; c = MS.corr(D[tv_ok[i0 + i]][1], vthumb[j])
            if c >= MS.CORR and (st not in best or c > best[st]["corr"]):
                best[st] = dict(stem=st, reason="near_dup_trainval", match=tv_ok[i0 + i], align=nm, hamming=int(dist[i, j]), corr=round(c, 4))
    for st in ok:
        if D[imgs[st]][0] in tv_sha: removed.append(dict(stem=st, reason="exact_sha_trainval"))
        elif st in best: removed.append(best[st])
        else: keep.append(st)
    for d in ("images/test", "labels/test"): os.makedirs(OUT + "/" + d, exist_ok=True)
    for st in keep:
        ext = os.path.splitext(imgs[st])[1].lower()
        shutil.copy2(imgs[st], OUT + "/images/test/" + st + ext)
        open(OUT + "/labels/test/" + st + ".txt", "w", newline="\n").write("\n".join(conv[st]) + ("\n" if conv[st] else ""))
    kneg = sum(not conv[s] for s in keep)
    summ = dict(source=src, paired=len(stems), kept=len(keep), kept_negative=kneg, kept_positive=len(keep) - kneg,
                kept_instances=sum(len(conv[s]) for s in keep), removed=len(removed),
                removed_by_reason={r: sum(x["reason"] == r for x in removed) for r in {x["reason"] for x in removed}},
                class_map=MAP, other_boxes_dropped=nother, rule=dict(hamming_max=MS.HAM, luma_corr_min=MS.CORR),
                trainval_reference=len(tv))
    json.dump(dict(summary=summ, removed=removed), open(OUT + "/dfs_manifest.json", "w"), indent=1)
    print(json.dumps(summ, indent=1)); print("DFS_SETUP_DONE  ->  R1_EXPECT_TEST=%d" % len(keep))

if __name__ == "__main__":
    main()
