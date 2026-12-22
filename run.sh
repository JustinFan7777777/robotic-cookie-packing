#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export PYTHONPATH="$PWD/policy:$PWD/src:$PWD/third_party/a3_dual_arm_sim/src"
export AIAGENT_VISION_CHECKPOINT="$PWD/course-final.pt" AIAGENT_VISION_DEVICE=cpu
export FXL_SCAN_VARIANT=corrected PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
unset FXL_SCAN_FOLDER AIAGENT_OCCUPANCY_CONFLICT_LOG
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
py=(uv run --frozen --no-sync python)
course=("${py[@]}" -m a3_dual_arm_sim.workflows.course_benchmark_cli --policy rim_pick:make_policy)

new_output() {
    mkdir -p outputs
    out=$(mktemp -d "outputs/$1-XXXXXX")
    echo "Output directory: $out"
}

case "${1:-}" in
    check)
        sha256sum --quiet -c runtime.sha256
        sha256sum --quiet -c contents.sha256
        new_output check
        "${course[@]}" --seed-start 0 --dry-run --output "$out/plan.json" >/dev/null
        "${py[@]}" verify.py check "$out/plan.json"
        ;;
    smoke|one)
        if [[ $1 == smoke ]]; then
            set -- one 2x5 basic 20000
        fi
        [[ $# == 4 ]] || { echo "Usage: bash run.sh one TASK PROFILE SEED" >&2; exit 2; }
        new_output episode
        "${py[@]}" -m a3_dual_arm_sim.workflows.benchmark_cookie_batch_cli \
            --protocol course-v1 --policy rim_pick:make_policy --task "$2" --profile "$3" \
            --seed-start "$4" --episodes 1 --workers 1 --output "$out/episode.json"
        "${py[@]}" verify.py one "$out/episode.json" "$2" "$3" "$4"
        ;;
    full)
        start=${2:-0}
        new_output full
        "${course[@]}" --seed-start "$start" --workers "${3:-4}" --output "$out/report.json"
        "${py[@]}" -m aiagentproject.course_eval table "$out/report.json" --markdown "$out/summary.md"
        "${py[@]}" verify.py full "$out/report.json" "$start"
        ;;
    *)
        echo "Usage: bash run.sh {check|smoke|one TASK PROFILE SEED|full [SEED_START [WORKERS]]}" >&2
        exit 2
        ;;
esac
