Subjects: 6, reps: 498

## Rep counting (detected vs partner-counted; only recordings with a real partner count)
```
          recordings  MAE  exact_match
exercise                              
lunge            1.0  0.0          1.0
squat            3.0  0.0          1.0
all              4.0  0.0          1.0
```

## Rep counting vs protocol target (10 reps, 5 calibration) — NOT independent ground truth
```
              recordings    MAE  exact_match
exercise                                    
jumping_jack        14.0  0.429        0.643
lunge               14.0  0.500        0.714
squat               24.0  0.125        0.875
all                 52.0  0.308        0.769
```

## Exercise recognition (LOSO)
- RF: accuracy 0.849 ± 0.113, macro-F1 0.837 ± 0.125
- CNN: accuracy 0.823 ± 0.139, macro-F1 0.805 ± 0.165

## Rep quality (clean / shallow / rushed)
| model | split | macro-F1 (mean ± std over folds) | accuracy |
|---|---|---|---|
| RF | loso | 0.735 ± 0.177 | 0.783 ± 0.133 |
| RF | within | 0.922 ± 0.020 | 0.922 ± 0.020 |
| CNN | loso | 0.677 ± 0.195 | 0.756 ± 0.141 |
| CNN | within | 0.988 ± 0.023 | 0.989 ± 0.023 |

## Rep quality per exercise (subjects with all three conditions only)
| exercise | subjects | model | LOSO macro-F1 |
|---|---|---|---|
| lunge | 4 | RF | 0.588 ± 0.249 |
| lunge | 4 | CNN | 0.308 ± 0.128 |
| jumping_jack | 4 | RF | 0.641 ± 0.130 |
| jumping_jack | 4 | CNN | 0.642 ± 0.186 |

## RF feature importance
```
mean_jerk           0.235
peak_velocity       0.183
range_of_motion     0.152
ascent_duration     0.131
rep_duration        0.099
descent_duration    0.090
bottom_pause        0.064
tempo_ratio         0.046
```

## Ablation: sensors (CNN, quality, LOSO)
- acc_only: macro-F1 0.527 ± 0.238
- gyro_only: macro-F1 0.629 ± 0.176
- both: macro-F1 0.677 ± 0.195

## Learning curve
```
 n_train_subjects model  macro_f1   std
                1    rf     0.614 0.179
                1   cnn     0.380 0.296
                2    rf     0.508 0.067
                2   cnn     0.476 0.097
                3    rf     0.574 0.083
                3   cnn     0.552 0.313
                4    rf     0.574 0.065
                4   cnn     0.492 0.244
                5    rf     0.564 0.046
                5   cnn     0.653 0.175
```

## Counterfactual coaching (LOSO; per-user vs global exemplar; DiCE vs exemplar search)
```
    exercise setting   method condition  n_reps  advice_correct_%  advice_correct_cnn_flagged_%  sparsity_mean_changed  validity_%  feasibility_%  rf_says_clean_%  disagreement_cnn_flawed_rf_clean_%
jumping_jack  global     dice    rushed     5.0              40.0                           NaN                    1.8       100.0          100.0             20.0                                 0.0
jumping_jack  global     dice   shallow     9.0               0.0                           NaN                    1.6       100.0          100.0              0.0                                 0.0
jumping_jack  global exemplar    rushed     5.0              20.0                           NaN                    1.0       100.0          100.0             20.0                                 0.0
jumping_jack  global exemplar   shallow     9.0               0.0                           NaN                    1.0       100.0          100.0              0.0                                 0.0
       lunge  global     dice    rushed     9.0              88.9                           NaN                    1.8       100.0          100.0              0.0                                 0.0
       lunge  global     dice   shallow    10.0              30.0                           NaN                    1.7       100.0          100.0             30.0                                 0.0
       lunge  global exemplar    rushed     9.0             100.0                           NaN                    1.0       100.0          100.0              0.0                                 0.0
       lunge  global exemplar   shallow    10.0              40.0                           NaN                    1.3       100.0          100.0             30.0                                 0.0
       squat  global     dice    rushed    19.0              78.9                          83.3                    2.3       100.0          100.0              0.0                                 0.0
       squat  global     dice   shallow    20.0              40.0                          47.1                    1.9       100.0          100.0             10.0                                 0.0
       squat  global exemplar    rushed    19.0              15.8                          16.7                    1.2        73.7          100.0              0.0                                 0.0
       squat  global exemplar   shallow    20.0               0.0                           0.0                    1.5        94.4          100.0             10.0                                 0.0
       squat    user     dice    rushed    19.0              47.4                          50.0                    1.4        68.4          100.0              0.0                                 0.0
       squat    user     dice   shallow    20.0              25.0                          17.6                    2.0       100.0           77.8             10.0                                 0.0
       squat    user exemplar    rushed    19.0               0.0                           0.0                    0.8        52.6          100.0              0.0                                 0.0
       squat    user exemplar   shallow    20.0              10.0                           5.9                    0.7        50.0          100.0             10.0                                 0.0
```
