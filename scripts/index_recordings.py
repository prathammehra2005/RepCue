"""Build data/meta/recordings.csv from whatever is in data/raw, tolerating messy file names.

Raw files are never renamed: each row points at the real file through the `file` column.
Existing rows (and any partner-counted manual_rep_count) are preserved. New rows get an EMPTY
manual_rep_count and a note, because we must not invent ground truth.
"""
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, META = ROOT / "data" / "raw", ROOT / "data" / "meta" / "recordings.csv"


def parse(name: str):
    n = re.sub(r"[\s_]+", "_", name.lower())
    ex = ("jumping_jack" if "jump" in n else "lunge" if "lunge" in n else "squat" if "squat" in n or "sqaut" in n else None)
    cond = ("calibration" if re.search(r"calib|caliber", n) else
            "rushed" if "rush" in n else next((c for c in ("clean", "shallow") if c in n), None))
    return ex, cond


rows = []
for f in sorted(RAW.glob("*/*")):
    if f.suffix.lower() not in (".zip", ".csv"):
        continue
    ex, cond = parse(f.stem)
    if not ex or not cond:
        print(f"[skip] cannot parse {f.relative_to(RAW)}")
        continue
    rows.append(dict(subject=f.parent.name, exercise=ex, condition=cond, set=1,
                     manual_rep_count=None, notes="", file=str(f.relative_to(RAW)).replace("\\", "/")))
new = pd.DataFrame(rows)
if META.exists():
    old = pd.read_csv(META, skipinitialspace=True)
    for c in ("subject", "exercise", "condition"):
        old[c] = old[c].astype(str).str.strip()
    if "file" not in old:
        old["file"] = None
    key = ["subject", "exercise", "condition", "set"]
    new = new.merge(old[key + ["manual_rep_count", "notes"]], on=key, how="left", suffixes=("", "_old"))
    new["manual_rep_count"] = new["manual_rep_count_old"]
    new["notes"] = new["notes_old"].fillna("")
    new = new.drop(columns=["manual_rep_count_old", "notes_old"])
new.loc[new["manual_rep_count"].isna() & (new["notes"] == ""), "notes"] = "no partner count recorded"
dups = new.duplicated(["subject", "exercise", "condition", "set"], keep=False)
if dups.any():
    print("[warning] duplicate rows:\n", new[dups])
new.to_csv(META, index=False)
print(f"Wrote {len(new)} rows for {new['subject'].nunique()} subjects -> {META}")
print(new.groupby(["subject", "exercise"])["condition"].apply(lambda s: ",".join(sorted(s))).to_string())
