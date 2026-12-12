#!/usr/bin/env bash
# install_r1.sh -- run ON THE SERVER:  bash ~/Norqobil/r1_kit/install_r1.sh
# Everything (conda, env, pip cache, torch/ultralytics caches) stays inside ~/Norqobil.
set -euo pipefail
R="$HOME/Norqobil"
export CONDA_PKGS_DIRS="$R/.conda_pkgs" PIP_CACHE_DIR="$R/.cache/pip"
mkdir -p "$R/envs" "$R/.cache" "$R/logs"

CONDA=""
if   [ -x "$R/miniforge3/bin/conda" ]; then CONDA="$R/miniforge3/bin/conda"
elif [ -x "$R/miniconda3/bin/conda" ]; then CONDA="$R/miniconda3/bin/conda"
elif [ -x "$R/anaconda3/bin/conda" ];  then CONDA="$R/anaconda3/bin/conda"
fi
if [ -z "$CONDA" ]; then
  echo "No conda under ~/Norqobil -> installing Miniforge into $R/miniforge3"
  curl -fsSL -o "$R/.cache/miniforge.sh" \
    https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
  bash "$R/.cache/miniforge.sh" -b -p "$R/miniforge3"
  CONDA="$R/miniforge3/bin/conda"
fi
echo "conda: $CONDA"

ENV="$R/envs/r1"
if [ ! -x "$ENV/bin/python" ]; then
  "$CONDA" create -y -p "$ENV" python=3.11
fi
PY="$ENV/bin/python"
"$PY" -m pip install --upgrade pip
"$PY" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
"$PY" -m pip install "ultralytics==8.4.83" "albumentations==2.0.8" pillow pyyaml
"$PY" -m pip check || true

cat > "$R/r1_kit/r1_env.sh" <<EOT
# source ~/Norqobil/r1_kit/r1_env.sh
export R1_HOME="$R"
export PATH="$ENV/bin:\$PATH"
export YOLO_CONFIG_DIR="$R/.ultralytics" TORCH_HOME="$R/.cache/torch" MPLCONFIGDIR="$R/.cache/mpl"
export PIP_CACHE_DIR="$R/.cache/pip" XDG_CACHE_HOME="$R/.cache"
EOT
echo "INSTALL_DONE  ->  source $R/r1_kit/r1_env.sh && python $R/r1_kit/check_env.py"
