"""Command-line interface for ch-audit."""
import argparse
import json
import pandas as pd
from .core import empirical_power_atlas, check_library_skew


def main():
    parser = argparse.ArgumentParser(description="ch-audit: donor-level CH single-cell power & null auditing")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pow = sub.add_parser("power", help="Generate K x delta empirical power atlas from a paired DE CSV with an SD column")
    p_pow.add_argument("--de-csv", required=True, help="CSV containing between-donor paired SD column")
    p_pow.add_argument("--sd-col", default="sd", help="Column name for paired between-donor SD (default: sd)")
    p_pow.add_argument("--pi1", type=float, default=0.05, help="Assumed fraction of truly DE genes (default: 0.05)")
    p_pow.add_argument("--out", required=True, help="Output CSV path")

    p_floor = sub.add_parser("floor", help="Print exact two-sided donor sign-flip minimum achievable p-values")
    p_floor.add_argument("--k-min", type=int, default=3)
    p_floor.add_argument("--k-max", type=int, default=12)

    p_sk = sub.add_parser("check-skew", help="Check pseudobulk library-size skew risk for limma-voom at small K")
    p_sk.add_argument("--libs", nargs="+", type=float, required=True, help="Pseudobulk library sizes")
    p_sk.add_argument("--k", type=int, required=True, help="Number of paired donors K")

    args = parser.parse_args()
    if args.cmd == "power":
        df = pd.read_csv(args.de_csv)
        atlas = empirical_power_atlas(df[args.sd_col].values, pi1=args.pi1)
        atlas.to_csv(args.out, index=False)
        print(f"Saved power atlas ({len(atlas)} rows) -> {args.out}")
    elif args.cmd == "floor":
        rows = [{"K": k, "nontrivial_flips": 2 ** k - 2, "unique_pairs": 2 ** (k - 1) - 1,
                 "exact_p_min": 1.0 / (2 ** (k - 1))} for k in range(args.k_min, args.k_max + 1)]
        print(json.dumps(rows, indent=2))
    elif args.cmd == "check-skew":
        print(json.dumps(check_library_skew(args.libs, args.k), indent=2))


if __name__ == "__main__":
    main()
