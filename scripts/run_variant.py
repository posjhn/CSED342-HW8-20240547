"""Train a Problem 3 variant with model-config overrides, without editing files.

The overrides are saved in the checkpoint's model_config, so evaluate.py and
sample.py rebuild the same model without needing this script.

Example (run from the repository root):
    python scripts/run_variant.py --set norm=pre --set dropout=0.0 -- \
        --module model_refined --config configs/refined.json --out runs/p3/pre_ln
"""
import argparse
import functools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import model_refined  # noqa: E402
import train  # noqa: E402


def parse_value(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def main():
    if "--" in sys.argv:
        split = sys.argv.index("--")
        own, rest = sys.argv[1:split], sys.argv[split + 1:]
    else:
        own, rest = sys.argv[1:], []
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--set", action="append", default=[], metavar="FIELD=VALUE",
                        help="Override a GPTConfig field in model_refined_config.py.")
    args = parser.parse_args(own)
    overrides = {}
    for item in args.set:
        key, _, value = item.partition("=")
        overrides[key] = parse_value(value)
    if overrides:
        model_refined.GPTConfig = functools.partial(model_refined.GPTConfig, **overrides)
    if "--module" not in rest:
        rest = ["--module", "model_refined", *rest]
    print(f"config overrides: {overrides}", flush=True)
    train.main(rest)


if __name__ == "__main__":
    main()
