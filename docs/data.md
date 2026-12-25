# Data and leakage checks

The source is the Kaggle dataset [One of the Biggest Brazilian Cancers Center](https://www.kaggle.com/datasets/jhonatankobylarz/one-of-the-biggest-brazilian-cancers-center), `heg_sample_data.csv`, published by jhonatankobylarz. The file contains 13,652 rows and 73 columns including an exported index. The loader removes that index and validates the remaining 72 columns.

There is no patient or encounter identifier in the file. Each row is treated as one independent encounter, but multiple rows may come from the same patient. Patient-level separation cannot be verified, and performance may be optimistic. The file also lacks absolute timestamps and a documented outcome horizon.

The publisher already standardised the values, including time gaps; they are not in clinical units. Any additional scaling must be fitted on the training partition alone and applied unchanged to validation and test. Logistic regression, KNN, and neural models fit their additional scaling on training data only.

A check of the downloaded file found two duplicate predictor rows, both with matching outcomes. A naive seed-42 stratified split places one duplicated row in both train and test. The split removes duplicate predictor rows first and rejects conflicting outcomes for identical predictors, then stratifies 70/15/15 with seed 42. `duplicate_overlap` checks for shared predictor rows across each pair of splits. This does not detect different windows from the same patient.

The single-feature leakage screen tests every numeric predictor against all possible one-sided cutoffs in either direction and flags accuracy at or above 99%. No feature met that threshold in the downloaded file. This is a descriptive screen, not proof of absence of leakage: multivariable relationships, temporal leakage, and undocumented label construction remain untested. Do not select features or tune models using test outcomes.
