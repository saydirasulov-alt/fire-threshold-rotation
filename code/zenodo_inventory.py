"""zenodo_inventory.py -- list what goes into the Zenodo record and how big it is (no upload).
Runs on the PC (and, with --root ~/Norqobil, on the server). Writes zenodo_inventory.csv beside --out.
    python r1_kit\\zenodo_inventory.py --root <ROOT> --out results/zenodo_inventory_pc.csv
"""
import argparse, csv, glob, hashlib, os
GROUPS = [
    ("code", ["r1_kit/*.py", "r1_kit/*.sh", "r1_kit/*.yaml", "r1_kit/jobs2.txt"]),
    ("preregistration", ["r1_kit/PREREG_R1.md", "r1_kit/SHA256SUMS"]),
    ("split_manifests", ["data/lists/f2_split_manifest.json", "data/lists/f2_*.txt", "data/r1/lists/r1_split_manifest.json",
                         "data/r1/lists/r1_*.txt", "data/external/dfs/dfs_manifest.json", "results/server_r1/r1_split_manifest.json"]),
    ("configs", ["runs/*/*/args.yaml", "runs/r1/*/args.yaml"]),
    ("run_records", ["runs/*/*/r1_run.json", "runs/*/*/results.csv", "runs/r1/*/r1_run.json", "runs/r1/*/results.csv"]),
    ("checkpoints_last", ["runs/f2/*/weights/last.pt", "runs/r1/*/weights/last.pt", "runs/r1_server/*/weights/last.pt"]),
    ("dumps", ["results/*/dumps/*.npz", "results/r1/dumps/*.npz"]),
    ("audit_outputs", ["results/*/*.txt", "results/*/*.json", "results/*/*.csv", "results/r1/*.txt", "results/r1/*.json", "results/r1/*.csv"]),
]
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--sha", action="store_true", help="also hash every file (slow)"); a = ap.parse_args()
    root = os.path.abspath(os.path.expanduser(a.root)); rows, seen = [], set()
    for g, pats in GROUPS:
        for pat in pats:
            for p in glob.glob(os.path.join(root, pat)):
                rp = os.path.relpath(p, root).replace("\\", "/")
                if rp in seen or not os.path.isfile(p) or "/runs/r1_failed/" in "/" + rp: continue
                seen.add(rp); h = hashlib.sha256(open(p, "rb").read()).hexdigest() if a.sha else ""
                rows.append(dict(group=g, path=rp, bytes=os.path.getsize(p), sha256=h))
    os.makedirs(os.path.dirname(os.path.join(root, a.out)) or ".", exist_ok=True)
    with open(os.path.join(root, a.out), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["group", "path", "bytes", "sha256"]); w.writeheader(); [w.writerow(r) for r in rows]
    tot = {}
    for r in rows: tot.setdefault(r["group"], [0, 0]); tot[r["group"]][0] += 1; tot[r["group"]][1] += r["bytes"]
    for g, (n, b) in tot.items(): print("%-18s %6d files  %8.1f MB" % (g, n, b / 1e6))
    print("TOTAL %d files %.2f GB" % (len(rows), sum(r["bytes"] for r in rows) / 1e9))
if __name__ == "__main__":
    main()
