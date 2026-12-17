#!/bin/bash
# Build PyTorch3D from source. This is necessary only when the prebuilt wheel that
# requirements.txt pins (dl.fbaipublicfiles.com) cannot be downloaded:
#
#   grep -v '^pytorch3d' requirements.txt > /tmp/requirements-no-pytorch3d.txt
#   pip install --no-deps -r /tmp/requirements-no-pytorch3d.txt \
#       --extra-index-url https://download.pytorch.org/whl/cu121
#   bash scripts/build_pytorch3d.sh [VENV_PATH]    (default: ./.venv)
#
# The build takes about 20 minutes. TORCH_CUDA_ARCH_LIST selects the GPU architecture
# (default 8.0 for A100).
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENV=${1:-$ROOT/.venv}
source "$VENV/bin/activate"
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-8.0} FORCE_CUDA=1 MAX_JOBS=${MAX_JOBS:-8}
pip install --no-build-isolation --no-deps \
    "pytorch3d @ https://codeload.github.com/facebookresearch/pytorch3d/tar.gz/f34104cf6ebefacd7b7e07955ee7aaa823e616ac"
python -c "import pytorch3d; from pytorch3d.ops import sample_farthest_points; print('pytorch3d', pytorch3d.__version__)"
