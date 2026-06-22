#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/home/ubuntu/project-ariadne"
STORAGE_LOGBOOK_ROOT="/home/ubuntu/ischemist/logbooks"
DEVICE="cuda:0"
EXECUTE=false
RUN_PROMPT_T=true
RUN_BEAM_SWEEP=true
RELINK_CHECKPOINTS=false

RUN_NAMES=(
    "r4-causal-24x3-0x0-256-tv-rou-T-TL-TLSe-TSe-muon-lr=1e-3"
    "r4-causal-24x3-0x0-256-tv-rea-T-TL-TLSe-TSe-muon-lr=1e-3"
)

PROMPT_T_CONFIGS=(
    "data/logbooks/r4-causal-24x3-0x0-256-tv-rou-T-TL-TLSe-TSe-muon-lr=1e-3/evaluations/rc-mkt-lin-500-prompt=t-14b.yaml"
    "data/logbooks/r4-causal-24x3-0x0-256-tv-rou-T-TL-TLSe-TSe-muon-lr=1e-3/evaluations/rc-ref-cnv-400-prompt=t-14b.yaml"
    "data/logbooks/r4-causal-24x3-0x0-256-tv-rou-T-TL-TLSe-TSe-muon-lr=1e-3/evaluations/rc-ref-lin-600-prompt=t-14b.yaml"
    "data/logbooks/r4-causal-24x3-0x0-256-tv-rou-T-TL-TLSe-TSe-muon-lr=1e-3/evaluations/rc-ref-lng-84-prompt=t-14b.yaml"
    "data/logbooks/r4-causal-24x3-0x0-256-tv-rea-T-TL-TLSe-TSe-muon-lr=1e-3/evaluations/rc-mkt-lin-500-prompt=t-14b.yaml"
    "data/logbooks/r4-causal-24x3-0x0-256-tv-rea-T-TL-TLSe-TSe-muon-lr=1e-3/evaluations/rc-ref-cnv-400-prompt=t-14b.yaml"
    "data/logbooks/r4-causal-24x3-0x0-256-tv-rea-T-TL-TLSe-TSe-muon-lr=1e-3/evaluations/rc-ref-lin-600-prompt=t-14b.yaml"
    "data/logbooks/r4-causal-24x3-0x0-256-tv-rea-T-TL-TLSe-TSe-muon-lr=1e-3/evaluations/rc-ref-lng-84-prompt=t-14b.yaml"
)

BEAM_SWEEP_CONFIGS=(
    "data/logbooks/r4-causal-24x3-0x0-256-tv-rou-T-TL-TLSe-TSe-muon-lr=1e-3/evaluations/rc-mkt-lin-500-prompt=t-14b.yaml"
    "data/logbooks/r4-causal-24x3-0x0-256-tv-rea-T-TL-TLSe-TSe-muon-lr=1e-3/evaluations/rc-mkt-lin-500-prompt=t-14b.yaml"
)

BEAM_SIZES=(1 5 10 20 30 50)

usage() {
    echo "usage: $0 [--project-root path] [--storage-logbook-root path] [--device cuda:0] [--execute] [--skip-prompt-t] [--skip-beam-sweep] [--relink-checkpoints]"
    echo
    echo "prints commands by default. add --execute to run them."
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --project-root)
            PROJECT_ROOT="$2"
            shift 2
            ;;
        --storage-logbook-root)
            STORAGE_LOGBOOK_ROOT="$2"
            shift 2
            ;;
        --device)
            DEVICE="$2"
            shift 2
            ;;
        --execute)
            EXECUTE=true
            shift
            ;;
        --skip-prompt-t)
            RUN_PROMPT_T=false
            shift
            ;;
        --skip-beam-sweep)
            RUN_BEAM_SWEEP=false
            shift
            ;;
        --relink-checkpoints)
            RELINK_CHECKPOINTS=true
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "unexpected argument: $1" >&2
            usage
            exit 1
            ;;
    esac
done

cd "$PROJECT_ROOT"

ensure_checkpoints() {
    local run_name="$1"
    local storage_checkpoint_dir="$STORAGE_LOGBOOK_ROOT/$run_name/training/checkpoints"
    local stage_checkpoint_dir="$PROJECT_ROOT/data/logbooks/$run_name/training/checkpoints"

    if [ ! -d "$storage_checkpoint_dir" ]; then
        echo "missing storage checkpoints: $storage_checkpoint_dir" >&2
        exit 1
    fi

    mkdir -p "$(dirname "$stage_checkpoint_dir")"

    if [ -L "$stage_checkpoint_dir" ]; then
        if [ "$(readlink "$stage_checkpoint_dir")" = "$storage_checkpoint_dir" ]; then
            return
        fi
        if ! $RELINK_CHECKPOINTS; then
            echo "checkpoint symlink points elsewhere: $stage_checkpoint_dir" >&2
            echo "rerun with --relink-checkpoints to replace it" >&2
            exit 1
        fi
        rm "$stage_checkpoint_dir"
    elif [ -e "$stage_checkpoint_dir" ]; then
        if ! $RELINK_CHECKPOINTS; then
            echo "using existing checkpoint path: $stage_checkpoint_dir" >&2
            return
        fi
        rm -rf "$stage_checkpoint_dir"
    fi

    ln -s "$storage_checkpoint_dir" "$stage_checkpoint_dir"
}

run_bench() {
    local config_path="$1"
    shift
    local command=(uv run scripts/evaluation/run-bench.py "$config_path" --device "$DEVICE" "$@")

    printf '%q ' "${command[@]}"
    printf '\n'

    if $EXECUTE; then
        "${command[@]}"
    fi
}

for run_name in "${RUN_NAMES[@]}"; do
    ensure_checkpoints "$run_name"
done

if $RUN_PROMPT_T; then
    for config_path in "${PROMPT_T_CONFIGS[@]}"; do
        if $RUN_BEAM_SWEEP && [[ "$config_path" == *"/rc-mkt-lin-500-prompt=t-14b.yaml" ]]; then
            continue
        fi
        run_bench "$config_path"
    done
fi

if $RUN_BEAM_SWEEP; then
    if [ ! -f "data/retrocast/1-benchmarks/definitions/mkt-lin-500.json.gz" ]; then
        echo "skip beam sweep: missing data/retrocast/1-benchmarks/definitions/mkt-lin-500.json.gz" >&2
        exit 0
    fi

    for config_path in "${BEAM_SWEEP_CONFIGS[@]}"; do
        for beam_size in "${BEAM_SIZES[@]}"; do
            run_bench "$config_path" --beam "$beam_size"
        done
    done
fi
