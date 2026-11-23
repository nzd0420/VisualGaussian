#!/usr/bin/env bash
# Run ON a cloud GPU instance, once: make the Python environment the servers need.
#
#   bash scripts/setup_cloud.sh
#
# Expects an image that already has PyTorch with CUDA and the CUDA compiler (nvcc), as
# AutoDL's PyTorch images do. The environment is venv/ in the project folder; it reuses
# the image's PyTorch and adds the rest. gsplat compiles its CUDA code here, on its first
# import, which takes a few minutes.
set -euo pipefail
cd "$(dirname "$0")/.."
for dir in /root/miniconda3/bin /usr/local/cuda/bin; do
  if [ -d "$dir" ]; then PATH="$dir:$PATH"; fi
done
command -v nvcc >/dev/null || { echo "nvcc not found: gsplat cannot compile" >&2; exit 1; }
python -c "import torch; assert torch.cuda.is_available()" \
  || { echo "this Python has no PyTorch with CUDA" >&2; exit 1; }

[ -d venv ] || python -m venv --system-site-packages venv
source venv/bin/activate
pip install -q "numpy<2" opencv-python-headless scikit-learn imageio tqdm pillow gsplat==1.5.3
pip install -q "git+https://github.com/rmbrualla/pycolmap@cc7ea4b7301720ac29287dbe450952511b32125e"
[ -d third_party/gsplat ] || git clone -q --depth 1 --branch v1.5.3 \
  https://github.com/nerfstudio-project/gsplat.git third_party/gsplat
# Optional: without it the training server uses the same SSIM written in PyTorch.
# Built against the PyTorch already here: pip's isolated build would download another.
pip install -q --no-build-isolation "git+https://github.com/rahul-goel/fused-ssim" \
  || echo "fused-ssim not installed; the server will use its own SSIM"

echo "Compiling gsplat's CUDA code (a few minutes the first time)..."
python - <<'EOF'
import torch, gsplat
from gsplat.rendering import rasterization
n = 100
render, _, _ = rasterization(
    means=torch.randn(n, 3, device="cuda"), quats=torch.randn(n, 4, device="cuda"),
    scales=torch.rand(n, 3, device="cuda") * 0.1, opacities=torch.rand(n, device="cuda"),
    colors=torch.rand(n, 3, device="cuda"),
    viewmats=torch.eye(4, device="cuda")[None], Ks=torch.tensor(
        [[100.0, 0, 32], [0, 100.0, 32], [0, 0, 1]], device="cuda")[None],
    width=64, height=64)
print("gsplat", gsplat.__version__, "renders on", torch.cuda.get_device_name(0), tuple(render.shape))
EOF
echo "Environment ready: venv/"
