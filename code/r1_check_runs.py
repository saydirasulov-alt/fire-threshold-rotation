"""r1_check_runs.py -- consistency audit of the finished R1 training runs (no GPU needed).

For every run in ~/Norqobil/runs/r1: completed epochs, resumed or not, split-list SHAs, versions,
and args.yaml compared against the reference run of the same architecture. Arms may differ only in
name, seed and the augmentation list; anything else is reported as a violation.
"""
import glob, json, os, re, sys
import yaml
R = os.environ.get("R1_HOME", os.path.expanduser("~/Norqobil"))
RUNS = os.path.join(R, "runs", "r1")
ALLOWED = {"name", "seed", "augmentations", "save_dir", "resume"}
bad, rows, ref, shas = [], [], {}, set()
for d in sorted(glob.glob(os.path.join(RUNS, "*"))):
    n = os.path.basename(d); m = re.match(r"(.+)_(base|c4|rand)_s(\d+)$", n)
    if not m: continue
    arch, arm, seed = m.group(1), m.group(2), int(m.group(3))
    info = json.load(open(os.path.join(d, "r1_run.json"))) if os.path.exists(os.path.join(d, "r1_run.json")) else None
    args = yaml.safe_load(open(os.path.join(d, "args.yaml"))) if os.path.exists(os.path.join(d, "args.yaml")) else {}
    rc = os.path.join(d, "results.csv")
    ep = max(0, sum(1 for l in open(rc) if l.strip()) - 1) if os.path.exists(rc) else 0
    if info is None:
        rows.append("%-20s INCOMPLETE (no r1_run.json), epochs %d" % (n, ep)); continue
    shas.add(json.dumps(info["split_list_sha256"], sort_keys=True))
    if info["epochs"] != ep: bad.append("%s: r1_run.json says %d epochs, results.csv has %d" % (n, info["epochs"], ep))
    if info["resumed"]: bad.append("%s: run was resumed" % n)
    if int(args.get("seed", -1)) != seed: bad.append("%s: args seed %s != name seed %d" % (n, args.get("seed"), seed))
    aug = str(args.get("augmentations", ""))
    want = {"base": ("RandomRotate90" not in aug and "Rotate(" not in aug), "c4": "RandomRotate90" in aug,
            "rand": "Rotate(" in aug and "RandomRotate90" not in aug}[arm]
    if not want: bad.append("%s: augmentation list does not match arm %s" % (n, arm))
    if not args.get("deterministic", False): bad.append("%s: deterministic is off" % n)
    key = arch
    if key not in ref: ref[key] = (n, args)
    else:
        rn, ra = ref[key]
        diff = sorted(k for k in set(ra) | set(args) if k not in ALLOWED and ra.get(k) != args.get(k))
        if diff: bad.append("%s vs %s: args differ in %s" % (n, rn, ", ".join("%s=%r/%r" % (k, args.get(k), ra.get(k)) for k in diff)))
    import csv, math
    lossbad = [r["epoch"] for r in csv.DictReader(open(rc)) for k in r if "loss" in k and r[k].strip() and not math.isfinite(float(r[k]))]
    if lossbad: bad.append("%s: non-finite training loss from epoch %s (run unusable)" % (n, lossbad[0].strip()))
    w = sorted(os.listdir(os.path.join(d, "weights")))
    rows.append("%-20s epochs %3d  resumed %-5s  ultralytics %s  torch %s  weights %s" % (n, ep, info["resumed"], info["ultralytics"], info["torch"], " ".join(w)))
print("\n".join(rows))
if len(shas) != 1: bad.append("split list SHAs differ across runs: %d distinct" % len(shas))
print("\nsplit SHA sets across completed runs: %d (must be 1)" % len(shas))
print("VIOLATIONS: %d" % len(bad)); [print("  -", b) for b in bad]
print("RUNS_OK" if not bad else "RUNS_CHECK_FAILED")
