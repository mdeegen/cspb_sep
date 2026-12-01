#!/usr/bin/env bash
# Add spatial.scp to a BF separation dataset.
# Usage: bash data_prep/prepare_spatial_scp.sh ORIGINAL_MDM_ROOT TARGET_ROOT
set -euo pipefail
[[ $# -eq 2 ]] || { echo "Usage: $0 ORIGINAL_MDM_ROOT TARGET_ROOT" >&2; exit 2; }
original=$(realpath "$1")
target=$(realpath "$2")
for split in train dev test Train Eval Test; do
    [[ -d "$original/$split" && -d "$target/$split" ]] || continue
    [[ -f "$original/$split/mix.scp" ]] || { echo "Missing $original/$split/mix.scp" >&2; exit 1; }
    cp "$original/$split/mix.scp" "$target/$split/spatial.scp"
    echo "Created $target/$split/spatial.scp"
done
