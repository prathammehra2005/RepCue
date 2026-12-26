# RepCue — explainable squat-quality coaching from a single pocketed phone

**CSD361 – Introduction to Machine Learning**, Shiv Nadar University
· Pratham Mehra  · Tanmay Makhija 

A phone in the trouser pocket records accelerometer + gyroscope signals while a person exercises. RepCue
(1) counts the repetitions, (2) classifies each repetition as **clean / shallow / rushed**, and (3) for flawed
repetitions finds the smallest change in interpretable features that would make it clean (DiCE counterfactuals
inside a feasible range) and turns it into a coaching sentence. Primary model: 1D-CNN on the raw 6-channel
window. Baseline: Random Forest on 8 hand-crafted features. Base paper: PoseGuru (CVPR Workshops 2025).

The report is `RepCue_Report.pdf` (source: `report/`). Every number in it comes from this code.

---------------------------------------------------------------------------------------------------

## 1. Folder structure

```
RepCue_Report.pdf          final IEEE report (also report/report.pdf, LaTeX source report/report.tex)
README.md                  this file
requirements.txt           dependencies
RECORDING_PROTOCOL.md      how the data was recorded
src/repcue/                the library
    io.py                    load phyphox CSV/zip, merge accelerometer + gyroscope, resample to 50 Hz
    preprocess.py            filtering, gravity / thigh angle (complementary filter)
    segment.py               repetition segmentation (find_peaks; landing pairs for jumping jacks)
    features.py              8 interpretable features per repetition
    dataset.py               builds the rep table (reps.csv) and raw windows (windows.npy, 6x128)
    models/rf.py             Random Forest baseline
    models/cnn.py            1D-CNN (primary) + augmentation
    train.py                 leave-one-person-out and within-person cross-validation
    evaluate.py              all metrics, confusion matrices, ablations, advice evaluation
    recourse.py              DiCE / exemplar counterfactual search, feasible ranges
    coaching.py              feature change -> sentence
    pipeline.py              inference used by the demo app + training of the demo models
app/streamlit_app.py       demo application
scripts/                   run_all.py (one command), index_recordings.py, check_recording.py,
                           make_report_numbers.py, make_signal_figure.py, make_workflow_figure.py,
                           make_synthetic.py (code test only, see section 7)
tests/                     unit tests
data/raw/<person>/         the recorded phyphox exports (never edited)
data/meta/recordings.csv   labels: one row per recording
data/processed/            generated (reps.csv, windows.npy, counts.csv)
data/demo/                 three real squat recordings for the demo
models/                    trained demo models (generated)
results/                   tables, figures, summary.md, logs (generated)
report/                    LaTeX source, generated tables / macros, figures
```

## 2. Requirements

* Python 3.12 (tested), CPU only (no GPU needed), about 1 GB of disk.
* Install the dependencies (exact versions used for the report are in `results/environment.txt`):

```powershell
pip install -r requirements.txt
```

If `torch` is slow to install, the CPU build is enough:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`.

Run every command below **from the project root folder** (the folder containing this README).

## 3. Dataset requirements

The dataset was collected by the authors (6 volunteers, 52 recordings, 498 repetitions) and is included
in `data/raw` (about 3 MB); there is no public download. To run on your own data:

* **Recording:** phyphox, accelerometer *with gravity* + gyroscope, 50 Hz. Phone in the right front trouser
  pocket, screen against the leg, top pointing down. Stand still ~2 s at the start and end.
* **Export:** phyphox -> Export data -> CSV. The zip contains `Accelerometer.csv` and `Gyroscope.csv`
  (a single CSV with both sensors also works).
* **Place the file** in `data/raw/<person>/` (any file name that contains the exercise and condition,
  e.g. `squat_shallow_3.zip`).
* **Labels:** `data/meta/recordings.csv` with columns
  `subject, exercise, condition, set, manual_rep_count, notes, file`.
  `exercise` is `squat`, `lunge` or `jumping_jack`; `condition` is `clean`, `shallow`, `rushed` or
  `calibration` (5 clean squats). `manual_rep_count` is optional (rows noted "not partner-counted" are
  ignored by the counting evaluation). `python scripts/index_recordings.py` creates or extends this file
  from the files in `data/raw` and keeps existing counts.

## 4. Reproduce every number in the report (one command)

```powershell
python scripts/run_all.py
```

This (1) builds `data/processed/`, (2) evaluates everything and writes `results/` and (3) trains the demo
models into `models/`. It takes roughly 15–30 minutes on a laptop CPU (most of it is the counterfactual
evaluation). Random seeds are fixed, so rerunning gives the same results on the same software versions;
other versions or CPUs may differ in the last digits.

Useful variants:

```powershell
python scripts/run_all.py --fast          # fewer CNN epochs, quick check only (numbers will differ)
python scripts/run_all.py --skip-eval     # only build the dataset and train the demo models (~1 min)
```

Outputs (the result logs):

| file | content |
|---|---|
| `results/summary.md` | **all results in one readable file** (rep counting, recognition, quality, ablations, advice) |
| `results/summary.json` | the same, machine readable |
| `results/tables/*.csv` | per-fold scores, per-class metrics, learning curve, per-repetition advice, ... |
| `results/figures/*.png` | confusion matrices, learning curve |
| `results/dataset_build_log.txt` | per-recording repetition counts |
| `results/test_log.txt` | unit-test output |
| `results/environment.txt` | exact software and hardware used |

Rebuild the report from the results (needs LaTeX; or upload the `report/` folder to Overleaf):

```powershell
python scripts/make_signal_figure.py P03
python scripts/make_workflow_figure.py
python scripts/make_report_numbers.py
cd report
tectonic report.tex
```

## 5. Run the demo app

```powershell
python -m streamlit run app/streamlit_app.py
```

Open the address it prints (http://localhost:8501). Upload a phyphox export (csv or zip), or pick one of the
pre-recorded sets and press "Analyse pre-recorded set". The app shows the thigh-angle plot with every
repetition shaded by its verdict, a verdict and confidence per repetition (clean = green, shallow = orange,
rushed = red) and the coaching sentence for flawed repetitions. The demo models in `models/` are trained on
all people, so the pre-recorded demo sets are not a held-out test. Verdicts and advice are only produced for
squats; lunges and jumping jacks are counted.

Check one recording right after recording it (rep count and plot in `results/checks/`):

```powershell
python scripts/check_recording.py data/raw/P03/squat_shallow_3.zip --exercise squat --expected 10
```

## 6. Tests

```powershell
python -m pytest -q tests
```

## 7. About the synthetic data generator

`scripts/make_synthetic.py` creates fake signals in the real file layout. It exists only to test that the
code runs end to end (`python scripts/run_all.py --synthetic --fast` writes to `data/synthetic`,
`results/synthetic`, `models/synthetic`, all marked). **No number in the report comes from synthetic data.**

## 8. Notes

* Evaluation protocol: leave-one-person-out; the test person never appears in training. Quality
  classification (clean / shallow / rushed) is trained and evaluated on squats, the exercise all people
  recorded under all three conditions; lunge and jumping-jack quality are exploratory.
* The coaching evaluation uses at most 12 flawed repetitions per person (`--recourse-max`) to bound run time.
* Limitations (few people, one phone, protocol-target rep counts) are discussed in the report.
