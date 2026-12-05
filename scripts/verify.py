"""Check that a reproduction run matches the numbers reported in the paper.

Usage: python scripts/verify.py <reproduction_outputs_dir> [reference_dir]

Compares every macro in numbers.json (the values quoted in the manuscript text) and the
selected hyperparameters. Timing and model-size values depend on hardware and are reported,
not enforced.
"""
import json
import sys
from pathlib import Path

HARDWARE_DEPENDENT = ("Fit", "Inf", "Size")


def main(repro_dir: str, ref_dir: str = "paper_outputs") -> int:
    repro = json.loads(Path(repro_dir, "numbers.json").read_text())
    ref = json.loads(Path(ref_dir, "numbers.json").read_text())

    mismatched, skipped = [], []
    for key, expected in sorted(ref.items()):
        got = repro.get(key)
        if key.startswith(HARDWARE_DEPENDENT):
            skipped.append(key)
        elif got != expected:
            mismatched.append((key, expected, got))

    # hyperparameters chosen by the tuning stage must also match
    run_root = Path(repro_dir).parent
    ref_tuning = json.loads(Path("results", "tuning.json").read_text())
    new_tuning_path = run_root / "results" / "tuning.json"
    if new_tuning_path.exists():
        new_tuning = json.loads(new_tuning_path.read_text())
        for model, rec in ref_tuning.items():
            if new_tuning.get(model, {}).get("params") != rec["params"]:
                mismatched.append((f"tuning:{model}", rec["params"], new_tuning.get(model, {}).get("params")))

    checked = len(ref) - len(skipped)
    print(f"Checked {checked} reported values; skipped {len(skipped)} hardware-dependent timings/sizes.")
    if mismatched:
        print(f"{len(mismatched)} mismatch(es):")
        for key, expected, got in mismatched:
            print(f"  {key}: paper={expected!r} reproduction={got!r}")
        return 1
    print("All reported values reproduced exactly.")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
