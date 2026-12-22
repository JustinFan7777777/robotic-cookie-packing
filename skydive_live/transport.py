"""Launch a single interactive process. Only its SSH connection carries control messages."""

import hashlib
import shlex
import subprocess
from pathlib import Path

from generalization import PROFILES

ROOT = Path(__file__).resolve().parent
TASKS = ("missing-columns", "2x5")
REMOTE = r"""
set -eu
cd "${A3_PROJECT_ROOT:?Set A3_PROJECT_ROOT on the remote host}"
release="$PWD"
sim="$PWD/third_party/a3_dual_arm_sim"
test "$(git -C "$sim" rev-parse HEAD)" = 2c36be484fe4f3eb5abc1c73c03597a887ef68fd
(cd "$release" && echo "2f07aea7bf36b88ad133e04717566d2c92184d7780f03bccb69c93d9a5f9ba31  contents.sha256" | sha256sum --quiet -c - && sha256sum --quiet -c contents.sha256)
export UV_PROJECT_ENVIRONMENT="$PWD/.venv"
export PYTHONPATH="$release/policy:$release/src:$sim/src"
export AIAGENT_VISION_CHECKPOINT="$release/course-final.pt" AIAGENT_VISION_DEVICE=cpu
export FXL_SCAN_VARIANT=corrected PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID="${MUJOCO_EGL_DEVICE_ID:-0}"
mkdir -p "$PWD/outputs/session-logs"
job="$PWD/outputs/session-logs/skydive-$run.md"
set -C
printf '# A3 live demonstration %s\n\n- %s, launcher PID %s, interactive SSH.\n- One CPU thread, NVIDIA EGL, check the device mapping. No training.\n- Team %s, simulator 2c36be4, runtime b2d8ef66, adapter %s.\n- %s seed %s, about 2-5 minutes plus decisions, 10 minute decision timeout.\n- Stream and event log on the Mac in outputs/skydive-live/%s. Check with ps -p %s.\n' "$run" "$(date -Is)" "$$" "$(git rev-parse --short HEAD)" "$digest" "$task" "$seed" "$run" "$$" > "$job"
trap 'printf "%s\n" "- Closed $(date -Is), exit $?" >> "$job"' EXIT
uv run --frozen --no-sync python -u -c "$code" "$task" "$seed" "$short_pick" "$tilt_pick" "$profile"
"""


def launch(run, task, seed, errors, short_pick=0, tilt_pick=0, profile="tilt"):
    if profile not in {"tilt", "slip"} | PROFILES:
        raise ValueError("Unknown disturbance profile.")
    if any(type(n) is not int or n not in (0, 1, 2) for n in (short_pick, tilt_pick)):
        raise ValueError("Expected a control or a single perturbed attempt.")
    if short_pick and tilt_pick:
        raise ValueError("Only one intervention per episode is supported.")
    if task not in TASKS or type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError("Unknown task or seed")
    src = (ROOT / "simulation.py").read_bytes()
    settings = {
        "run": run,
        "task": task,
        "seed": str(seed),
        "short_pick": str(short_pick),
        "tilt_pick": str(tilt_pick),
        "profile": profile,
        "digest": hashlib.sha256(src).hexdigest(),
        "code": src.decode("utf-8"),
    }
    command = "\n".join(f"{k}={shlex.quote(v)}" for k, v in settings.items()) + "\n" + REMOTE
    return subprocess.Popen(
        [
            "ssh",
            "-T",
            "-oBatchMode=yes",
            "-oConnectTimeout=8",
            "-oServerAliveInterval=10",
            "-oServerAliveCountMax=2",
            "a3-simulator",
            command,
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=errors,
        text=True,
        bufsize=1,
    )
