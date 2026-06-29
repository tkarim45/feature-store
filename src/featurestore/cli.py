"""CLI — run the point-in-time leakage experiment and print the train/serve skew table."""
from __future__ import annotations

import argparse
import json

from .leakage import run


def main() -> None:
    ap = argparse.ArgumentParser(description="Demonstrate point-in-time correctness vs label leakage.")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    res = run(seed=args.seed)
    if args.json:
        print(json.dumps(res, indent=2))
        return

    m = res["_meta"]
    print("=" * 66)
    print(f"  FEATURE STORE — POINT-IN-TIME CORRECTNESS  "
          f"({m['n_users']} users, {m['test_n']} test)")
    print("=" * 66)
    print(f"{'join strategy':<22}{'offline acc':>13}{'online acc':>13}{'skew':>10}")
    print("-" * 66)
    for name, label in (("pit", "point-in-time"), ("leaky", "naive latest-value")):
        r = res[name]
        print(f"{label:<22}{r['offline']['accuracy']:>13.3f}"
              f"{r['online']['accuracy']:>13.3f}{r['train_serve_skew']:>10.3f}")
    print("-" * 66)
    leaky = res["leaky"]
    print(f"the leaky join scores {leaky['offline']['accuracy']:.0%} offline — and "
          f"{leaky['online']['accuracy']:.0%} in production.")
    print(f"point-in-time join: {res['pit']['offline']['accuracy']:.0%} offline = "
          f"{res['pit']['online']['accuracy']:.0%} online. consistent.")
    print("=" * 66)


if __name__ == "__main__":
    main()
