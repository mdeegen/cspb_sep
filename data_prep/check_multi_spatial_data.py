#!/usr/bin/env python3
"""Validate AMI/AliMeeting inputs for sep_encoder_multi."""
import argparse
from pathlib import Path
import soundfile as sf


def read_ids(path: Path):
    rows = {}
    with path.open() as handle:
        for line in handle:
            fields = line.rstrip("\n").split(None, 1)
            if len(fields) == 2:
                rows[fields[0]] = fields[1]
    return rows


def check_split(path: Path):
    required = ["wav.scp", "mix.scp", "s1.scp", "s2.scp"]
    maps = {}
    for name in required:
        file = path / name
        if not file.is_file() or file.stat().st_size == 0:
            raise RuntimeError(f"Missing or empty: {file}")
        maps[name] = read_ids(file)
    reference = set(maps["wav.scp"])
    for name, values in maps.items():
        if set(values) != reference:
            raise RuntimeError(f"ID mismatch in {path}: wav.scp vs {name}")
    first_id = next(iter(reference))
    audio_path = Path(maps["mix.scp"][first_id])
    info = sf.info(audio_path)
    if info.samplerate != 16000:
        raise RuntimeError(f"Expected 16 kHz, got {info.samplerate}: {audio_path}")
    if info.channels < 7:
        raise RuntimeError(f"Expected at least 7 channels for [0,2,4,6], got {info.channels}: {audio_path}")
    return len(reference), info.channels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ami-root", required=True)
    parser.add_argument("--alimeeting-root", required=True)
    args = parser.parse_args()
    roots = [("ami", Path(args.ami_root), ["train", "dev", "test"]),
             ("alimeeting", Path(args.alimeeting_root), ["Train", "Eval", "Test"])]
    for corpus, root, splits in roots:
        for split in splits:
            count, channels = check_split(root / split)
            print(f"OK {corpus}/{split}: {count} utterances, {channels} channels")


if __name__ == "__main__":
    main()
