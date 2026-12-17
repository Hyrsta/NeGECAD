#!/bin/bash
# Create the Python 3.10 environment of the paper from the pinned requirements.
#
# Usage: bash scripts/setup_env.sh [VENV_PATH]    (default: ./.venv)
#
# PyTorch3D installs from the prebuilt wheel (py310, cu121, torch 2.3.0) that requirements.txt
# pins. If that wheel host cannot be reached, use scripts/build_pytorch3d.sh.
#
# Root access is not necessary. A missing ensurepip or libGL.so.1 is installed into the venv.
# The variables PIP_INDEX_URL (pip) and UBUNTU_MIRROR (libGL packages) select mirrors.
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENV=${1:-$ROOT/.venv}
command -v python3.10 >/dev/null || { echo "error: python3.10 is not on PATH" >&2; exit 1; }

echo "creating the venv at $VENV"
if python3.10 -m ensurepip --version >/dev/null 2>&1; then
    python3.10 -m venv "$VENV"
else
    # Debian and Ubuntu remove ensurepip unless python3.10-venv is installed.
    echo "python3.10 has no ensurepip; installing pip from ${PIP_INDEX_URL:-https://pypi.org/simple}"
    python3.10 -m venv --without-pip "$VENV"
    "$VENV/bin/python" - <<'EOF'
import os, re, subprocess, sys, tempfile, urllib.parse, urllib.request
index = os.environ.get("PIP_INDEX_URL", "https://pypi.org/simple").rstrip("/") + "/pip/"
page = urllib.request.urlopen(index).read().decode()
href = re.search(r'href="([^"#]+/pip-24\.0-py3-none-any\.whl)', page).group(1)
wheel = os.path.join(tempfile.mkdtemp(), "pip-24.0-py3-none-any.whl")
urllib.request.urlretrieve(urllib.parse.urljoin(index, href), wheel)
subprocess.check_call([sys.executable, wheel + "/pip", "install", "--no-index", "-q", wheel])
EOF
fi
source "$VENV/bin/activate"
pip install --upgrade pip

# Install the pinned versions as they are (--no-deps). The pinned CadQuery commit declares
# multimethod<2.0 and nlopt>=2.9.0, but the paper environment used multimethod 2.0.2 and
# nlopt 2.7.1. A dependency resolution therefore fails.
pip install --no-deps -r "$ROOT/requirements.txt" --extra-index-url https://download.pytorch.org/whl/cu121
pip install --no-deps -e "$ROOT"

# The OpenCascade kernel of CadQuery loads libGL.so.1. Headless nodes often do not have it, so
# unpack the GLVND libGL of Ubuntu 22.04 into the venv when apt-get is not available.
if ! python -c "import ctypes; ctypes.CDLL('libGL.so.1')" 2>/dev/null; then
    if [ "$(id -u)" = 0 ] && command -v apt-get >/dev/null; then
        apt-get update -qq && apt-get install -y -qq --no-install-recommends libgl1
    elif command -v dpkg-deb >/dev/null; then
        echo "libGL.so.1 is missing: unpacking a user-space copy into $VENV/syslibs"
        MIRROR=${UBUNTU_MIRROR:-http://archive.ubuntu.com/ubuntu}
        mkdir -p "$VENV/syslibs/debs"
        for p in libglvnd0 libglx0 libgl1; do
            deb="$VENV/syslibs/debs/${p}_1.4.0-1_amd64.deb"
            python -c "import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])" \
                "$MIRROR/pool/main/libg/libglvnd/${p}_1.4.0-1_amd64.deb" "$deb"
            dpkg-deb -x "$deb" "$VENV/syslibs"
        done
        LINE='export LD_LIBRARY_PATH="$VIRTUAL_ENV/syslibs/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"'
        echo "$LINE" >> "$VENV/bin/activate"
        eval "$LINE"
    fi
fi
python -c "import cadquery" || {
    echo "error: cadquery does not import. Install libgl1 or use the Docker image." >&2
    exit 1
}
echo "done. Activate with: source $VENV/bin/activate"
