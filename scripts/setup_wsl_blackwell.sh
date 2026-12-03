#!/usr/bin/env bash
# EyeNeRF training env for NVIDIA Blackwell GPUs (RTX 50xx, compute capability 12.0) in WSL2.
#
# The authors' stack (setup_wsl_eyenerf.sh: CUDA 12.1, Python 3.8, torch 2.2.1+cu121) has no
# kernels for sm_120: torch fails with "no kernel image is available for execution on the
# device". This script builds the "eyenerf" conda env on a stack that does:
#   CUDA 12.8 toolkit, Python 3.10, torch 2.7.1+cu128, nerfstudio 1.0.2 (+ the pins that
#   matter from eyenerf/environment.yml), tiny-cuda-nn master compiled for sm_120, EyeNeRF.
# SAM / GroundingDINO (only for preprocessing your own captures) are not installed.
#
# Usage (inside Ubuntu 22.04, from the repo root; Miniforge may already exist):
#   bash scripts/setup_wsl_blackwell.sh
# REBUILD=1 deletes an existing "eyenerf" env first (e.g. one made by setup_wsl_eyenerf.sh).
# Safe to re-run: finished steps are skipped.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EYENERF_DIR="$REPO_ROOT/eyenerf"
DEPS_DIR="${EYENERF_DEPS:-$HOME/eyenerf-deps}"
CONDA_DIR="$HOME/miniforge3"
ENV_NAME="eyenerf"
CUDA_HOME_DIR="/usr/local/cuda-12.8"
TORCH_VER="2.7.1"

log()  { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
die()  { printf '\033[1;31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }

# --- 0. checks ------------------------------------------------------------------
grep -qi microsoft /proc/version || die "Run this inside WSL (Ubuntu 22.04)."
command -v nvidia-smi >/dev/null || die "nvidia-smi not found: update the NVIDIA driver on Windows, then 'wsl --shutdown'."
[[ -f "$EYENERF_DIR/pyproject.toml" ]] || die "eyenerf submodule is empty. Run: git submodule update --init"
GPU_ARCH="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1), compute capability $GPU_ARCH"

# --- 1. system packages + CUDA 12.8 toolkit (compiler only, never a driver) --------
APT_PKGS=(build-essential git wget curl unzip file ca-certificates libimage-exiftool-perl libgl1 libglib2.0-0)
if ! dpkg -s "${APT_PKGS[@]}" >/dev/null 2>&1; then
  log "System packages (sudo)"
  sudo apt-get update -y && sudo apt-get install -y "${APT_PKGS[@]}"
fi
if [[ ! -x "$CUDA_HOME_DIR/bin/nvcc" ]]; then
  log "CUDA 12.8 toolkit (sudo)"
  if ! dpkg -s cuda-keyring >/dev/null 2>&1; then
    wget -q -O /tmp/cuda-keyring.deb \
      https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-keyring_1.1-1_all.deb
    sudo dpkg -i /tmp/cuda-keyring.deb && rm /tmp/cuda-keyring.deb
  fi
  sudo apt-get update -y && sudo apt-get install -y cuda-toolkit-12-8
fi
export CUDA_HOME="$CUDA_HOME_DIR" PATH="$CUDA_HOME_DIR/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME_DIR/lib64:${LD_LIBRARY_PATH:-}"
export LIBRARY_PATH="/usr/lib/wsl/lib:$CUDA_HOME_DIR/lib64/stubs:${LIBRARY_PATH:-}"
nvcc --version | tail -1

# --- 2. conda env -------------------------------------------------------------------
if [[ ! -x "$CONDA_DIR/bin/conda" ]]; then
  log "Miniforge"
  wget -q -O /tmp/miniforge.sh \
    "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh"
  bash /tmp/miniforge.sh -b -p "$CONDA_DIR" && rm /tmp/miniforge.sh
  "$CONDA_DIR/bin/conda" init bash >/dev/null
fi
# shellcheck disable=SC1091
source "$CONDA_DIR/etc/profile.d/conda.sh"

if [[ "${REBUILD:-0}" == 1 ]] && conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  log "Removing old '$ENV_NAME' env"
  conda env remove -y -n "$ENV_NAME"
fi
if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  log "Conda env '$ENV_NAME' (Python 3.10)"
  conda create -y -n "$ENV_NAME" python=3.10 pip
fi
conda activate "$ENV_NAME"
python -c 'import sys; assert sys.version_info[:2] == (3, 10)' \
  || die "Env '$ENV_NAME' is not Python 3.10 (probably made by setup_wsl_eyenerf.sh). Re-run with REBUILD=1."

# Persist CUDA paths for every future 'conda activate eyenerf'.
mkdir -p "$CONDA_PREFIX/etc/conda/activate.d"
cat > "$CONDA_PREFIX/etc/conda/activate.d/cuda.sh" <<EOF
export CUDA_HOME=$CUDA_HOME_DIR
export PATH=$CUDA_HOME_DIR/bin:\$PATH
export LD_LIBRARY_PATH=$CUDA_HOME_DIR/lib64:\${LD_LIBRARY_PATH:-}
export TCNN_CUDA_ARCHITECTURES=$GPU_ARCH
# WSL keeps the driver's libcuda.so in /usr/lib/wsl/lib, which the conda linker does not search.
export LIBRARY_PATH=/usr/lib/wsl/lib:$CUDA_HOME_DIR/lib64/stubs:\${LIBRARY_PATH:-}
# torch >= 2.6 loads checkpoints with weights_only=True; nerfstudio 1.0.2 checkpoints hold
# more than tensors. Only ever loads checkpoints you trained yourself.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
EOF
export TCNN_CUDA_ARCHITECTURES="$GPU_ARCH" TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

# --- 3. Python packages ---------------------------------------------------------------
if ! python -c "import torch; assert torch.__version__.startswith('$TORCH_VER')" 2>/dev/null; then
  log "torch $TORCH_VER+cu128"
  pip install --upgrade pip
  pip install torch==$TORCH_VER torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
fi
if ! python -c "import nerfstudio" 2>/dev/null; then
  log "nerfstudio 1.0.2"
  # torch pinned so pip cannot swap it for a PyPI build; the other pins are the ones from
  # eyenerf/environment.yml whose newer releases break nerfstudio 1.0.2's API use.
  pip install nerfstudio==1.0.2 "torch==$TORCH_VER" "numpy<2" tyro==0.7.3 viser==0.1.21 \
    gsplat==0.1.6 nerfacc==0.5.2
fi
# EyeNeRF's own imports beyond nerfstudio's dependencies
python -c "import einops, kornia, rawpy, tifffile, gdown, exiftool" 2>/dev/null \
  || pip install "torch==$TORCH_VER" "numpy<2" einops kornia rawpy tifffile gdown pyexiftool==0.5.6
python - <<'PY'
import torch
print("torch", torch.__version__, "| CUDA", torch.version.cuda, "|", torch.cuda.get_device_name(0))
x = torch.randn(256, 256, device="cuda"); (x @ x).sum().item()  # fails here if torch has no kernels for this GPU
PY
command -v ffmpeg >/dev/null || { log "ffmpeg (conda-forge)"; conda install -y -q -c conda-forge ffmpeg; }

# --- 4. tiny-cuda-nn for this GPU -------------------------------------------------------
tcnn_ok() { python -W error -c "import tinycudann" 2>/dev/null; }  # -W error: a build for an older GPU only warns
if ! tcnn_ok; then
  log "tiny-cuda-nn (compiling for sm_$GPU_ARCH, ~10-20 min)"
  pip uninstall -y tinycudann 2>/dev/null || true
  TCNN_DIR="$DEPS_DIR/tiny-cuda-nn"
  mkdir -p "$DEPS_DIR"
  [[ -d "$TCNN_DIR/.git" ]] || git clone -q https://github.com/NVlabs/tiny-cuda-nn.git "$TCNN_DIR"
  git -C "$TCNN_DIR" fetch -q origin
  git -C "$TCNN_DIR" checkout -q -f origin/master
  git -C "$TCNN_DIR" submodule update -q --init --recursive
  rm -rf "$TCNN_DIR/bindings/torch/build"
  # its setup.py imports pkg_resources, which setuptools >= 81 no longer ships
  pip install "setuptools<81" wheel ninja
  pip install --no-build-isolation "$TCNN_DIR/bindings/torch"
  tcnn_ok || die "tiny-cuda-nn built but does not import cleanly"
fi

# --- 5. EyeNeRF ------------------------------------------------------------------------------
log "EyeNeRF (editable)"
case "$EYENERF_DIR" in
  /mnt/*)
    # setuptools cannot write egg-info on a Windows drive (Errno 1, Operation not permitted).
    # Same effect as 'pip install -e': a .pth puts eyenerf/ on sys.path, and a metadata-only
    # package built on the Linux disk registers the ns-train methods (entry points).
    SHIM="$DEPS_DIR/eyenerf-entrypoints"
    mkdir -p "$SHIM"
    awk '/^\[project.entry-points/{f=1} f' "$EYENERF_DIR/pyproject.toml" | tr -d '\r' > "$SHIM/eps.toml"
    cat > "$SHIM/pyproject.toml" <<EOF
[build-system]
requires = ["setuptools"]
build-backend = "setuptools.build_meta"
[project]
name = "eyenerf"
version = "1.0"
[tool.setuptools]
packages = []
$(cat "$SHIM/eps.toml")
EOF
    pip install --no-deps --force-reinstall "$SHIM"
    echo "$EYENERF_DIR" > "$(python -c 'import site; print(site.getsitepackages()[0])')/eyenerf_src.pth"
    ;;
  *) pip install --no-deps -e "$EYENERF_DIR" ;;
esac

# --- 6. verify -------------------------------------------------------------------------------
log "Verifying"
python - <<'PY'
import torch, tinycudann as tcnn, nerfstudio, eyenerf.eyenerf_config, exiftool
net = tcnn.Network(3, 3, {"otype": "FullyFusedMLP", "activation": "ReLU", "output_activation": "None",
                          "n_neurons": 64, "n_hidden_layers": 2})
net(torch.rand(1024, 3, device="cuda")).sum().backward()
print("torch", torch.__version__, "| CUDA", torch.version.cuda, "|", torch.cuda.get_device_name(0))
print("tiny-cuda-nn forward/backward, nerfstudio, eyenerf, pyexiftool: OK")
PY
(cd "$EYENERF_DIR" && ns-train cornea --help >/dev/null) && echo "ns-train cornea: OK"

echo -e "\nDone. In a new shell: conda activate $ENV_NAME"
