#!/usr/bin/env bash
set -euo pipefail

LOGBOOK_ROOT="/home/ubuntu/ischemist/logbooks"
EXECUTE=false

usage() {
    echo "usage: $0 [--logbook-root path] [--execute]"
    echo
    echo "dry-run by default. deletes tlsd/tsd evaluation artifacts for all r4 logbooks only with --execute."
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --logbook-root)
            LOGBOOK_ROOT="$2"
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

if [ ! -d "$LOGBOOK_ROOT" ]; then
    echo "missing logbook root: $LOGBOOK_ROOT" >&2
    exit 1
fi

if $EXECUTE; then
    echo "mode: execute"
else
    echo "mode: dry-run"
fi
echo "root: $LOGBOOK_ROOT"

tmpfile=$(mktemp)
trap 'rm -f "$tmpfile"' EXIT

find "$LOGBOOK_ROOT" -maxdepth 1 -type d -name 'r4-*' | sort | while read -r run_dir; do
    eval_dir="$run_dir/evaluations"
    [ -d "$eval_dir" ] || continue

    find "$eval_dir" -depth \( -type d -o -type f \) \( -iname '*tlsd*' -o -iname '*tsd*' \) \
        -print >> "$tmpfile"

    find "$eval_dir" -type f \( -name '*.yaml' -o -name '*.yml' \) -print | while read -r yaml_path; do
        if grep -Eiq 'prompt_mode:[[:space:]]*["'\'']?(tlsd|tsd)["'\'']?[[:space:]]*$' "$yaml_path"; then
            if [ "$(basename "$yaml_path")" = "eval_config.yaml" ]; then
                dirname "$yaml_path" >> "$tmpfile"
            else
                echo "$yaml_path" >> "$tmpfile"
            fi
        fi
    done
done

sort -u "$tmpfile" | sort -r | while read -r path; do
    [ -n "$path" ] || continue
    echo "delete $path"
    if $EXECUTE; then
        rm -rf -- "$path"
    fi
done
