"""check_env.py -- run on the server after `source ~/Norqobil/r1_kit/r1_env.sh`."""
import os, sys, shutil, platform
ok = True
def need(cond, msg):
    global ok
    print(("  OK   " if cond else "  FAIL ") + msg); ok &= bool(cond)
print("python", platform.python_version(), sys.executable)
need(sys.executable.startswith(os.path.expanduser("~/Norqobil/")), "interpreter lives inside ~/Norqobil")
import torch, ultralytics, albumentations, numpy, PIL
print("torch", torch.__version__, "cuda", torch.version.cuda, "| ultralytics", ultralytics.__version__,
      "| albumentations", albumentations.__version__, "| numpy", numpy.__version__, "| pillow", PIL.__version__)
need(ultralytics.__version__ == "8.4.83", "ultralytics pinned to 8.4.83")
need(albumentations.__version__ == "2.0.8", "albumentations pinned to 2.0.8")
need(torch.cuda.is_available(), "CUDA available")
if torch.cuda.is_available():
    name = torch.cuda.get_device_name(0); cap = torch.cuda.get_device_capability(0)
    print("  gpu:", name, "sm_%d%d" % cap, "| torch arch list:", torch.cuda.get_arch_list())
    need("sm_%d%d" % cap in torch.cuda.get_arch_list(), "torch build supports this GPU (sm_%d%d)" % cap)
    a = torch.randn(2048, 2048, device="cuda"); b = (a @ a).sum().item()
    need(b == b, "CUDA matmul runs")
free = shutil.disk_usage(os.path.expanduser("~/Norqobil")).free / 1e9
need(free > 100, "free disk under ~/Norqobil: %.0f GB" % free)
for k in ("YOLO_CONFIG_DIR", "TORCH_HOME"):
    need(os.environ.get(k, "").startswith(os.path.expanduser("~/Norqobil")), "%s inside ~/Norqobil" % k)
print("ENV_OK" if ok else "ENV_FAIL"); sys.exit(0 if ok else 1)
