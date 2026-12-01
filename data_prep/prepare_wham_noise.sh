#!/usr/bin/env bash
# Create tr.scp, cv.scp, and tt.scp for downstream/sep_ami/simu_mch_data.py.
#
# Usage:
#   bash data_prep/prepare_wham_noise.sh /path/to/wham_noise [output_dir]
#
# The input directory must contain split directories named tr, cv, and tt.
# Each split may contain WAV files recursively. WAV files must be 16 kHz.

set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo "Usage: $0 WHAM_NOISE_DIR [OUTPUT_DIR]" >&2
    exit 2
fi

noise_root=$(realpath "$1")
output_dir=$(realpath -m "${2:-$1}")

if [[ ! -d "$noise_root" ]]; then
    echo "Noise directory does not exist: $noise_root" >&2
    exit 1
fi

mkdir -p "$output_dir"

for split in tr cv tt; do
    split_dir="$noise_root/$split"
    scp_file="$output_dir/$split.scp"

    if [[ ! -d "$split_dir" ]]; then
        echo "Missing split directory: $split_dir" >&2
        exit 1
    fi

    mapfile -t wav_files < <(find "$split_dir" -type f \( -iname '*.wav' -o -iname '*.WAV' \) -print | sort)

    if [[ ${#wav_files[@]} -eq 0 ]]; then
        echo "No WAV files found in: $split_dir" >&2
        exit 1
    fi

    : > "$scp_file"
    declare -A seen_ids=()

    for wav_path in "${wav_files[@]}"; do
        if [[ "$wav_path" =~ [[:space:]] ]]; then
            echo "WAV path contains whitespace, unsupported by CSPB parser: $wav_path" >&2
            exit 1
        fi

        rel_path=${wav_path#"$split_dir/"}
        utt_id=${rel_path//\//_}
        utt_id=${utt_id%.wav}
        utt_id=${utt_id%.WAV}

        if [[ -n "${seen_ids[$utt_id]:-}" ]]; then
            echo "Duplicate noise ID in $split: $utt_id" >&2
            exit 1
        fi
        seen_ids[$utt_id]=1
        printf '%s %s\n' "$utt_id" "$wav_path" >> "$scp_file"
    done

    echo "Created $scp_file ($(wc -l < "$scp_file") files)"
done

echo "WHAM noise SCP preparation complete: $output_dir"
