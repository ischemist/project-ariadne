#!/usr/bin/env bash
set -euo pipefail

# --- configuration ---
REMOTE_SSH="lama100"
REMOTE_PROJECT_ROOT="/home/ubuntu/project-ariadne"

# sequence roots needed by current training configs:
# - training + validation sequences live under the retrocast training dataset root
# - benchmark eval sequences are used as test-loss sets
DATA_TO_UPLOAD=(
    "data/retrocast/training/paroutes/v2026-05-12/reaction-holdout-n1-n5"
    "data/retrocast/1-benchmarks/mkt-cnv-160/eval-sequences"
    "data/retrocast/1-benchmarks/mkt-lin-500/eval-sequences"
)

# --- color codes for output ---
GREEN='\033[0;32m'
YELLOW='\033[0;33m'
CYAN='\033[0;36m'
RED='\033[0;31m'
NC='\033[0m' # no color

# --- script logic ---
SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
PROJECT_ROOT=$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)

if [ -z "$PROJECT_ROOT" ]; then
    echo -e "${RED}error: could not find project root. make sure you are in a git repository.${NC}"
    exit 1
fi

cd "$PROJECT_ROOT"

usage() {
    echo "usage: $0 [-u] [-m] [-c]"
    echo "  sync data with the remote training server."
    echo
    echo "  options:"
    echo "    -u    upload training/validation/test sequence data"
    echo "    -m    download metrics (from data/logbooks/**/training/metrics)"
    echo "    -c    download checkpoints (from data/logbooks/**/training/checkpoints)"
    echo "    -e    download evaluations (from data/logbooks/**/evaluations)"
    echo "    -h    show this help message"
    echo
    echo "  example: ./scripts/remote/sync.sh -m"
}

# parse options
UPLOAD=false
DOWNLOAD_METRICS=false
DOWNLOAD_CHECKPOINTS=false
DOWNLOAD_EVALUATIONS=false

while getopts "umceh" opt; do
  case $opt in
    u) UPLOAD=true ;;
    m) DOWNLOAD_METRICS=true ;;
    c) DOWNLOAD_CHECKPOINTS=true ;;
    e) DOWNLOAD_EVALUATIONS=true ;;
    h) usage; exit 0 ;;
    \?) usage; exit 1 ;;
  esac
done

if ! $UPLOAD && ! $DOWNLOAD_METRICS && ! $DOWNLOAD_CHECKPOINTS && ! $DOWNLOAD_EVALUATIONS; then
    echo -e "${YELLOW}no action specified. use -u, -m, -c, or -e.${NC}"
    usage
    exit 1
fi

# define rsync options
RSYNC_OPTS=("-azu" "--info=progress2")

# --- execute actions ---

if $UPLOAD; then
    echo -e "${CYAN}--- uploading sequence data ---${NC}"
    uploaded=0
    for data_path in "${DATA_TO_UPLOAD[@]}"; do
        LOCAL_DATA_SRC="${PROJECT_ROOT}/${data_path}"
        REMOTE_DATA_DEST_PARENT="${REMOTE_PROJECT_ROOT}/$(dirname "${data_path}")"

        if [ ! -d "$LOCAL_DATA_SRC" ]; then
            echo -e "${YELLOW}warning: local data directory not found, skipping upload:${NC} ${LOCAL_DATA_SRC}"
        else
            echo "local source:  ./${data_path}"
            echo "remote dest:   ${REMOTE_SSH}:${REMOTE_DATA_DEST_PARENT}/"
            ssh "${REMOTE_SSH}" "mkdir -p ${REMOTE_DATA_DEST_PARENT}"
            rsync "${RSYNC_OPTS[@]}" "${LOCAL_DATA_SRC}" "${REMOTE_SSH}:${REMOTE_DATA_DEST_PARENT}/"
            uploaded=$((uploaded + 1))
        fi
    done
    if [ "$uploaded" -gt 0 ]; then
        echo -e "${GREEN}upload complete (${uploaded}/${#DATA_TO_UPLOAD[@]} paths synced).${NC}"
    else
        echo -e "${YELLOW}no paths were uploaded (all local directories missing).${NC}"
    fi
    echo
fi

if $DOWNLOAD_METRICS || $DOWNLOAD_CHECKPOINTS || $DOWNLOAD_EVALUATIONS; then
    REMOTE_SRC="${REMOTE_PROJECT_ROOT}/data/logbooks/"
    LOCAL_DEST="${PROJECT_ROOT}/data/logbooks/"
    mkdir -p "$LOCAL_DEST"
    echo "remote source: ${REMOTE_SSH}:${REMOTE_SRC}"
    echo "local dest:    ./data/logbooks/"

    # use an array for filter opts, it's more robust
    filter_opts=()
    if $DOWNLOAD_METRICS && ! $DOWNLOAD_CHECKPOINTS && ! $DOWNLOAD_EVALUATIONS; then
        echo -e "${CYAN}--- downloading metrics ONLY ---${NC}"
        # the pattern: include parent dirs, include the target, exclude everything else.
        filter_opts+=(--include='*/')
        filter_opts+=(--include='*/training/')
        filter_opts+=(--include='*/config.yaml')
        filter_opts+=(--include='*/training/metrics/**')
        filter_opts+=(--include='*/training/grpo_metrics/**')
        filter_opts+=(--exclude='*')

    elif ! $DOWNLOAD_METRICS && $DOWNLOAD_CHECKPOINTS && ! $DOWNLOAD_EVALUATIONS; then
        echo -e "${CYAN}--- downloading checkpoints ONLY ---${NC}"
        filter_opts+=(--include='*/')
        filter_opts+=(--include='*/training/')
        filter_opts+=(--include='*/training/checkpoints/**')
        filter_opts+=(--exclude='*')

    elif ! $DOWNLOAD_METRICS && ! $DOWNLOAD_CHECKPOINTS && $DOWNLOAD_EVALUATIONS; then
        echo -e "${CYAN}--- downloading evaluations ONLY ---${NC}"
        filter_opts+=(--include='*/')
        filter_opts+=(--include='*/evaluations/**')
        filter_opts+=(--exclude='*')

    else # multiple download types selected
        echo -e "${CYAN}--- downloading multiple artifact types (syncing all run data) ---${NC}"

        # no filters needed, sync everything
    fi

    rsync "${RSYNC_OPTS[@]}" "${filter_opts[@]}" "${REMOTE_SSH}:${REMOTE_SRC}" "${LOCAL_DEST}"

    echo -e "${GREEN}download complete.${NC}"
fi

echo -e "${GREEN}all sync operations finished.${NC}"
