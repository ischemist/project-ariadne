#!/usr/bin/env bash
set -euo pipefail

# --- configuration ---
# change these to match your setup
# REMOTE_USER="ubuntu"
# REMOTE_HOST="129.213.129.94"
# REMOTE_PROJECT_ROOT="/home/ubuntu/project-ariadne"
# REMOTE_SSH="${REMOTE_USER}@${REMOTE_HOST}"
#

REMOTE_PROJECT_ROOT="/global/cfs/cdirs/m410/morgunov/project-ariadne"
REMOTE_SSH="nersc"

# path to the specific training data folder you want to upload
# note: this is the full path from the project root.
DATA_TO_UPLOAD="data/processed/paroutes/splits/split_2025-10-09-21-52_seed42/sequences"

# --- color codes for output ---
GREEN='\033[0;32m'
YELLOW='\033[0;33m'
CYAN='\033[0;36m'
NC='\033[0m' # no color

# --- script logic ---
# find the project root directory (the one containing .git)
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
    echo "    -u    upload training data (${DATA_TO_UPLOAD})"
    echo "    -m    download metrics (from data/logbooks/training)"
    echo "    -c    download checkpoints (from data/logbooks/training/*/checkpoints/)"
    echo "    -h    show this help message"
    echo
    echo "  example: ./scripts/remote/sync.sh -m -c"
}

# parse options
UPLOAD=false
DOWNLOAD_METRICS=false
DOWNLOAD_CHECKPOINTS=false

while getopts "umch" opt; do
  case $opt in
    u) UPLOAD=true ;;
    m) DOWNLOAD_METRICS=true ;;
    c) DOWNLOAD_CHECKPOINTS=true ;;
    h) usage; exit 0 ;;
    \?) usage; exit 1 ;;
  esac
done

if [ "$UPLOAD" = false ] && [ "$DOWNLOAD_METRICS" = false ] && [ "$DOWNLOAD_CHECKPOINTS" = false ]; then
    echo -e "${YELLOW}no action specified. use -u, -m, or -c.${NC}"
    usage
    exit 1
fi

# define rsync options
# -a: archive mode (recursive, preserves permissions, etc.)
# -v: verbose
# -z: compress file data during the transfer
# --progress: show progress during transfer
# --delete: delete extraneous files from dest dirs
RSYNC_OPTS="-avz --progress"

# --- execute actions ---

if [ "$UPLOAD" = true ]; then
    echo -e "${CYAN}--- uploading training data ---${NC}"
    LOCAL_DATA_SRC="${PROJECT_ROOT}/${DATA_TO_UPLOAD}"

    # the remote path is the project root + the relative path of the data
    REMOTE_DATA_DEST_PARENT="${REMOTE_PROJECT_ROOT}/$(dirname ${DATA_TO_UPLOAD})"

    if [ ! -d "$LOCAL_DATA_SRC" ]; then
        echo -e "${YELLOW}warning: local data directory not found, skipping upload:${NC} ${LOCAL_DATA_SRC}"
    else
        echo "local source:  ./${DATA_TO_UPLOAD}"
        echo "remote dest:   ${REMOTE_SSH}:${REMOTE_DATA_DEST_PARENT}/"

        # first, ensure the parent directory exists on the remote
        ssh "${REMOTE_SSH}" "mkdir -p ${REMOTE_DATA_DEST_PARENT}"

        # then sync the directory itself. no trailing slash on source to copy the directory.
        rsync ${RSYNC_OPTS} "${LOCAL_DATA_SRC}" "${REMOTE_SSH}:${REMOTE_DATA_DEST_PARENT}/"
        echo -e "${GREEN}upload complete.${NC}"
    fi
    echo
fi

if [ "$DOWNLOAD_METRICS" = true ]; then
    echo -e "${CYAN}--- downloading metrics ---${NC}"
    REMOTE_METRICS_SRC="${REMOTE_PROJECT_ROOT}/data/logbooks/training/"
    LOCAL_METRICS_DEST="${PROJECT_ROOT}/data/logbooks/training/"

    echo "remote source: ${REMOTE_SSH}:${REMOTE_METRICS_SRC}"
    echo "local dest:    ./data/logbooks/training/"

    # ensure local directory exists
    mkdir -p "$LOCAL_METRICS_DEST"

    rsync ${RSYNC_OPTS} "${REMOTE_SSH}:${REMOTE_METRICS_SRC}" "${LOCAL_METRICS_DEST}"
    echo -e "${GREEN}metrics download complete.${NC}"
    echo
fi

if [ "$DOWNLOAD_CHECKPOINTS" = true ]; then
    echo -e "${CYAN}--- downloading checkpoints ---${NC}"
    REMOTE_CKPT_SRC="${REMOTE_PROJECT_ROOT}/data/logbooks/training/"
    LOCAL_CKPT_DEST="${PROJECT_ROOT}/data/logbooks/training/"

    echo "remote source: ${REMOTE_SSH}:${REMOTE_CKPT_SRC}"
    echo "local dest:    ./data/logbooks/training/"

    mkdir -p "$LOCAL_CKPT_DEST"

    rsync ${RSYNC_OPTS} --include="*/" --include="checkpoints/**" --exclude="*" "${REMOTE_SSH}:${REMOTE_CKPT_SRC}" "${LOCAL_CKPT_DEST}"
    echo -e "${GREEN}checkpoints download complete.${NC}"
    echo
fi

echo -e "${GREEN}all sync operations finished.${NC}"
