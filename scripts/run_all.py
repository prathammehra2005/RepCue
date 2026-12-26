"""One command to reproduce everything from raw recordings.

    python scripts/run_all.py                       # real data: data/ -> results/ + models/
    python scripts/run_all.py --synthetic --fast    # pipeline smoke test on synthetic data
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from repcue import evaluate  # noqa: E402
from repcue.dataset import build_dataset  # noqa: E402
from repcue.pipeline import train_artifacts  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--synthetic", action="store_true", help="use data/synthetic (generated if missing)")
ap.add_argument("--fast", action="store_true")
ap.add_argument("--skip-eval", action="store_true", help="only build the dataset and train demo models")
ap.add_argument("--recourse-max", type=int, default=12,
                help="max flawed reps per person in the coaching evaluation (the report uses 12; "
                     "higher = more repetitions but much slower)")
a = ap.parse_args()

if a.synthetic:
    data, results, models = ROOT / "data/synthetic", ROOT / "results/synthetic", ROOT / "models/synthetic"
    if not (data / "meta" / "recordings.csv").exists():
        import subprocess
        subprocess.run([sys.executable, str(ROOT / "scripts/make_synthetic.py"), "--out", str(data)], check=True)
else:
    data, results, models = ROOT / "data", ROOT / "results", ROOT / "models"

print("== 1/3 build dataset"); build_dataset(data)
if not a.skip_eval:
    print("== 2/3 evaluate")
    evaluate.main(["--root", str(data), "--out", str(results), "--recourse-max", str(a.recourse_max)]
                  + (["--fast"] if a.fast else []))
print("== 3/3 train demo models"); art = train_artifacts(data, fast=a.fast); art.save(models)
print(f"Done. Models in {models}" + ("  (SYNTHETIC)" if a.synthetic else ""))
