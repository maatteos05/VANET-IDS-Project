#!/usr/bin/env python3
"""
preprocess_fixed.py
-------------------
Parse all JSON logs from:
1. Internal results/ directory
2. External folders under ~/Downloads/vein_results_backup/vein_maat*/...

Outputs unified labeled dataset with attacker flag and attack type.
"""

import json, math, re, glob
import pandas as pd
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[1]
INTERNAL_RESULTS_DIR = PROJECT_ROOT / "results"
EXTERNAL_RESULTS_GLOB = Path.home() / "Downloads" / "vein_results_backup" / "veins_maat*"
OUTPUT_CSV = PROJECT_ROOT / "data" / "vanet_dataset.csv"

# ── Patterns ────────────────────────────────────────────────────
ID_PATTERN = re.compile(r"JSONlog-\d+-(\d+)-")
ATTACK_PATTERN = re.compile(r"A(\d+)")

ATTACK_TYPE_MAP = {
    "0": "normal",
    "1": "constant",
    "2": "offset",
    "4": "random",
    "8": "random_offset",
    "16": "eventual_stop",
}

# ── Functions ───────────────────────────────────────────────────

def load_ndjson(path: Path):
    with path.open() as fh:
        for ln in fh:
            ln = ln.strip()
            if ln:
                try:
                    yield json.loads(ln)
                except json.JSONDecodeError:
                    print(f"⚠️  JSON decode error in {path.name}: '{ln[:60]}…'")


def sender_from_filename(path: Path) -> str:
    m = ID_PATTERN.search(path.name)
    return m.group(1) if m else ""


def extract_attack_type(path: Path) -> (int, str):
    suffix = path.stem.split("-")[-1]
    m = ATTACK_PATTERN.match(suffix)
    if not m:
        return 0, "unknown"
    code = m.group(1)
    is_attacker = int(code != "0")
    attack_type = ATTACK_TYPE_MAP.get(code, "unknown")
    return is_attacker, attack_type


def normalize_message(raw: dict, src_file: Path) -> dict:
    pos = raw.get("pos", [None, None])
    spd = raw.get("spd", [0, 0])
    speed_mag = math.hypot(spd[0], spd[1])
    is_attacker, attack_type = extract_attack_type(src_file)

    return {
        "timestamp": raw.get("rcvTime"),
        "senderId": sender_from_filename(src_file),
        "posX": pos[0],
        "posY": pos[1],
        "speed": speed_mag,
        "msgType": raw.get("type"),
        "isAttacker": is_attacker,
        "attackType": attack_type,
    }


def process_result_folder(folder: Path) -> pd.DataFrame:
    rows = []
    for jlog in folder.glob("JSONlog-*.json"):
        for raw in load_ndjson(jlog):
            msg = normalize_message(raw, jlog)
            rows.append(msg)
    print(f"✓ {folder} → {len(rows)} messages parsed")
    return pd.DataFrame(rows)


def collect_all_result_dirs():
    result_dirs = []

    # Internal results/
    if INTERNAL_RESULTS_DIR.exists():
        result_dirs.extend([p for p in INTERNAL_RESULTS_DIR.iterdir() if p.is_dir()])

    # External vein_maat*/.../results/
    for path in glob.glob(str(EXTERNAL_RESULTS_GLOB)):
        p = Path(path)
        if p.is_dir():
            result_dirs.append(p)

    return result_dirs


def main():
    result_dirs = collect_all_result_dirs()
    if not result_dirs:
        print("❌ No valid result folders found.")
        return

    frames = [process_result_folder(p) for p in result_dirs]
    frames = [df for df in frames if not df.empty]

    if not frames:
        print("❌ No data extracted – check result folders.")
        return

    all_data = pd.concat(frames, ignore_index=True)
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    all_data.to_csv(OUTPUT_CSV, index=False)
    print(f"\n✅ Saved {len(all_data):,} rows → {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
