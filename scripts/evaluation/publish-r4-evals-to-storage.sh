#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/home/ubuntu/project-ariadne"
STORAGE_LOGBOOK_ROOT="/home/ubuntu/ischemist/logbooks"
EXECUTE=false

RUN_NAMES=(
    "r4-causal-24x3-0x0-256-tv-rea-T-TL-TLSe-TSe-muon-lr=1e-3"
    "r4-causal-24x3-0x0-256-tv-rou-T-TL-TLSe-TSe-muon-lr=1e-3"
    "r4-causal-12x3-0x0-256-tv-rea-T-TL-TLSe-TSe-muon-lr=1e-3"
    "r4-causal-12x3-0x0-256-tv-rou-T-TL-TLSe-TSe-muon-lr=1e-3"
)

usage() {
    echo "usage: $0 [--project-root path] [--storage-logbook-root path] [--execute]"
    echo
    echo "dry-run by default. rsyncs staged evaluations back to shared storage only with --execute."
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
        --execute)
            EXECUTE=true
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

RSYNC_OPTS=(-azu --info=progress2)

for run_name in "${RUN_NAMES[@]}"; do
    src="$PROJECT_ROOT/data/logbooks/$run_name/evaluations/"
    dest="$STORAGE_LOGBOOK_ROOT/$run_name/evaluations/"
    if [ ! -d "$src" ]; then
        echo "skip missing $src"
        continue
    fi
    echo "rsync $src -> $dest"
    if ! $EXECUTE; then
        continue
    fi
    mkdir -p "$dest"
    rsync "${RSYNC_OPTS[@]}" "$src" "$dest"
done
