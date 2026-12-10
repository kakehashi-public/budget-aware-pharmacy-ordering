"""Generate the synthetic pharmacies into data/synthetic/<preset>/.

    python data/generate.py            # both presets, seed 0
    python data/generate.py --seed 1

Each directory holds prescriptions.csv, dispensing.csv, drugs.csv and
pharmacy.json, the same raw tables the pipeline reads for real data.
"""

import argparse
import json
from pathlib import Path

from pharmacy_ordering import synthetic


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--presets", nargs="+", default=list(synthetic.PRESETS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(Path(__file__).parent / "synthetic"))
    args = ap.parse_args()
    for name in args.presets:
        prescriptions, dispensing, drugs, pharmacy = synthetic.generate(name, seed=args.seed)
        out = Path(args.out) / name
        out.mkdir(parents=True, exist_ok=True)
        prescriptions.to_csv(out / "prescriptions.csv", index=False, date_format="%Y-%m-%d")
        dispensing.to_csv(out / "dispensing.csv", index=False)
        drugs.to_csv(out / "drugs.csv", index=False)
        (out / "pharmacy.json").write_text(json.dumps(pharmacy, indent=2))
        print(f"{name}: {len(prescriptions):,} prescriptions, {len(dispensing):,} lines, "
              f"{len(drugs)} drugs -> {out}")


if __name__ == "__main__":
    main()
