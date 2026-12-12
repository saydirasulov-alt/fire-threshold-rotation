"""pack_data.py -- run ON THE LAPTOP (PowerShell, conda env 'fire'), from C:\\Users\\user\\fire-edge:

    python r1_kit\\pack_data.py

Writes C:\\Users\\user\\r1_data.tar (uncompressed) containing, under unified/:
  * every image and label file listed in data/unified/train_fairbase.txt and val_fairbase.txt
  * the D-Fire evaluation split (dfire/images/test, dfire/labels/test; 4306 frames)
  * lists/train_fairbase.txt and lists/val_fairbase.txt rewritten as RELATIVE paths (unified/...)
Nothing is filtered here; de-duplication is done on the server by make_r1_split.py, so the
pre-registered rule is applied by one script in one place.
"""
import os, sys, tarfile, io, hashlib, time

ROOT = "<ROOT>/data/unified/"
OUT = os.environ.get("R1_TAR", "C:/Users/user/r1_data.tar")

def norm(p): return p.strip().replace("\\", "/")
def rel(p):
    p = norm(p)
    if not p.lower().startswith(ROOT.lower()):
        sys.exit("ABORT: path outside %s: %s" % (ROOT, p))
    return "unified/" + p[len(ROOT):]
def label_of(img):
    a, b = img.rsplit("/images/", 1)
    return a + "/labels/" + os.path.splitext(b)[0] + ".txt"

files, lists = [], {}
for name in ("train_fairbase.txt", "val_fairbase.txt"):
    imgs = [norm(l) for l in open(ROOT + name, encoding="utf8") if l.strip()]
    lists[name] = [rel(p) for p in imgs]
    files += imgs
test_dir = ROOT + "dfire/images/test"
test = sorted(test_dir + "/" + f for f in os.listdir(test_dir))
if len(test) != 4306:
    sys.exit("ABORT: expected 4306 D-Fire test images, found %d" % len(test))
files += test

missing_img = [p for p in files if not os.path.exists(p)]
if missing_img:
    sys.exit("ABORT: %d listed images missing, e.g. %s" % (len(missing_img), missing_img[:3]))
labels = [label_of(p) for p in files]
have_lbl = sum(os.path.exists(l) for l in labels)
print("images %d (train %d, val %d, test %d); label files present %d"
      % (len(files), len(lists["train_fairbase.txt"]), len(lists["val_fairbase.txt"]), len(test), have_lbl), flush=True)

t0, seen = time.time(), set()
with tarfile.open(OUT, "w") as tf:
    for i, (img, lbl) in enumerate(zip(files, labels)):
        for p in (img, lbl):
            if p in seen or not os.path.exists(p): continue
            seen.add(p); tf.add(p, arcname=rel(p))
        if i % 5000 == 0: print("  %d/%d  %.0fs" % (i, len(files), time.time() - t0), flush=True)
    for name, rows in lists.items():
        data = ("\n".join(rows) + "\n").encode("utf8")
        ti = tarfile.TarInfo("unified/lists/" + name); ti.size = len(data)
        tf.addfile(ti, io.BytesIO(data))
h = hashlib.sha256()
with open(OUT, "rb") as fh:
    for chunk in iter(lambda: fh.read(1 << 24), b""): h.update(chunk)
print("WROTE %s  %.2f GB  sha256=%s" % (OUT, os.path.getsize(OUT) / 1e9, h.hexdigest()))
open(OUT + ".sha256", "w").write(h.hexdigest() + "  r1_data.tar\n")
print("PACK_DONE")
