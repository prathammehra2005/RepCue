# RepCue — recording protocol (real data)

This is the one part the code cannot do. Every number in the final report comes from these recordings.

**Goal:** 8 people × 10 files. Every exercise (squat, lunge, jumping jack) is recorded under every condition
(clean, shallow, rushed), plus 5 calibration squats. About 25–30 minutes per person.

## 0. Phone setup (done once)

1. Use **one phone for everyone** (yours, the realme). Different phones have different sensors.
2. In phyphox, use your **simple experiment** with **Accelerometer + Gyroscope at 50 Hz**.
   Use plain *Accelerometer* (it includes gravity), never "Linear Acceleration".
3. Set **⋮ → Timed run → start delay 4 s**. Then you press ▶, put the phone in the pocket, and stand still before recording begins.
4. Charge the phone and clear storage. Turn off notifications / Do Not Disturb, so nothing buzzes mid-set.

## 1. Phone placement (identical every time, for every person)

**Right front trouser pocket, screen facing the leg, top of the phone pointing down.**
The pocket should be snug (track pants are ideal). If the phone can wobble loose, tape the pocket shut or pick other trousers.
Same side every time, because the code's thigh angle assumes it.

## 2. How to record ONE file (≈2 minutes)

1. Press ▶ (timed run, 4 s delay). Put the phone in the pocket. **Stand still, upright.**
2. After the recording starts, **keep standing still for ~2 seconds.**
3. Do the set. The **partner counts the reps out loud and writes the number on the sheet.**
4. After the last rep, **stand still again for ~2 seconds**, then take the phone out and press ■.
5. ⋮ → *Export data* → **CSV (Comma, decimal point)** → save the `.zip`.
6. Rename it `<exercise>_<condition>_<set>.zip` and save it to `data/raw/<subject>/`
   (e.g. `data/raw/P02/lunge_shallow_1.zip`).
7. Add one row to `data/meta/recordings.csv` with the partner's count.
8. **Check it now:** `python scripts/check_recording.py data/raw/P02/lunge_shallow_1.zip --exercise lunge --expected 10`
   If the count is wrong, look at the plot in `results/checks/`. If the person really did a wrong number, fix the CSV count.
   If the signal is broken (phone slipped, no still period), **re-record it immediately.**

## 3. The 10 files per person

Do them in this order (squats first, jumping jacks last because they tire people out).
Rest ~1 minute between exercises.

| # | File name | Reps | How to perform it |
|---|---|---|---|
| 1 | `squat_calibration_1` | 5 | Their best, cleanest squats. Used to learn this person's own range. |
| 2 | `squat_clean_1` | 10 | Feet shoulder-width. Thighs go to about parallel. ~2 s down, short pause at the bottom, ~1 s up. Smooth. |
| 3 | `squat_shallow_1` | 10 | Go only about **halfway** down. Same speed. |
| 4 | `squat_rushed_1` | 10 | Drop **fast**, bounce out of the bottom, **no pause**. Depth still fairly deep. |
| 5 | `lunge_clean_1` | 10 | **Right leg forward** (the phone leg). Lower until the front thigh is about parallel, ~2 s down, push back up smoothly. |
| 6 | `lunge_shallow_1` | 10 | Right leg forward but only a small dip. The thigh barely rotates. |
| 7 | `lunge_rushed_1` | 10 | Right leg forward. Drop fast, bounce, no pause. |
| 8 | `jumping_jack_clean_1` | 10 | Full arm swing overhead, legs wide, steady rhythm (about one jack per second). |
| 9 | `jumping_jack_shallow_1` | 10 | **Small** jacks: legs barely apart, arms only half way up. |
| 10 | `jumping_jack_rushed_1` | 10 | As fast as possible, about two jacks per second. |

Every file is a single set of 10 reps in a row, except the calibration (5).
The three conditions must be **clearly different**. If a "shallow" set looks just like the clean one, redo it with more difference.

**Randomise the condition order** so tiredness doesn't line up with a condition. Rotate for each person:

| Person | Order of conditions inside each exercise |
|---|---|
| P01, P04, P07 | clean → shallow → rushed |
| P02, P05, P08 | shallow → rushed → clean |
| P03, P06 | rushed → clean → shallow |

(The file numbering above is the list of files, not the order you must do within the exercise.)

**If there is time (bonus):** a second squat set `squat_clean_2`, `squat_shallow_2`, `squat_rushed_2` (3 files, +7 min).
Squat is the demo exercise, so extra squat data helps the most.

## 4. Label sheet: `data/meta/recordings.csv`

```
subject,exercise,condition,set,manual_rep_count,notes
P02,squat,calibration,1,5,
P02,squat,clean,1,10,
P02,squat,shallow,1,10,"stopped one early -> 9"
```

* Exercise: `squat` / `lunge` / `jumping_jack`. Condition: `clean` / `shallow` / `rushed` / `calibration`. Type them exactly.
* `manual_rep_count` is **what the partner counted**, not what the code found.
* Note anything odd (phone slipped, person lost count, felt tired).

## 5. Same day

* Back up `data/raw` and `data/meta` at the end of the session (Drive / USB).
* **Never edit or rename files inside `data/raw` after the check**, except to fix a typo in a name.
* Use IDs `P01, P02, …`, never names. Ask each person's consent.

## 6. Demo recordings

* Record 2–3 sets of **5 squats with reps 2 and 4 deliberately shallow** and put them in `data/demo/`
  (these are the one-click fallback for the viva).
* Delete `data/demo/SYNTHETIC_demo_5_squats.csv` once you have a real one.
* Also record one **fresh person** who is not in the training set: a few shallow / rushed sets, to test the live demo on a stranger.

## 7. P01 top-up (the first person is missing 4 files)

`lunge_shallow_1`, `lunge_rushed_1`, `jumping_jack_shallow_1`, `jumping_jack_rushed_1`
(same pocket, same phone, same trousers if possible).

## 8. Time budget

| Step | Time |
|---|---|
| Setup / explain to the person | 3 min |
| 10 files × ~2 min (set + export + check) | 20–25 min |
| Rests | 3 min |
| **Per person** | **≈ 25–30 min** |
| **8 people** | **≈ 4 hours** |

## 9. If something goes wrong

| Problem | What to do |
|---|---|
| Rep count off by one | Look at the plot. If the person really did that many, fix the CSV. Otherwise re-record. |
| Plot looks noisy or has no flat start | Phone moved or no still period. Re-record. |
| Phone slid in the pocket mid-set | Re-record that file. |
| "No reps detected" | Wrong sensor or phone upside down. Check the placement and the experiment. |
