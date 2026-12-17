# CATIE labelled training data format

The FT-Transformer training script expects a labelled CSV containing these eight
numeric features, each normalized to the range 0–1, plus a `label` column:

- `login_anomaly`
- `unusual_time`
- `device_trust`
- `network_risk`
- `resource_risk`
- `behavior_score`
- `data_transfer_risk`
- `threatiq_score`
- `label` (for example, `Normal` or `Attack`)

Place a real, labelled and properly engineered dataset at
`datasets/training_data.csv`, then run `python train.py`.

## Important dataset note

The uploaded `.log`, `.txt` or `.csv` file analyzed by the app is the inference
input. It is not automatically the labelled training dataset. Do not rename
arbitrary columns from UNSW-NB15 or another dataset to CATIE feature names
without documenting a defensible feature-engineering mapping. Raw UNSW-NB15 does
not automatically contain this exact eight-feature schema.

## Demo pipeline only

Run `python generate_demo_training_data.py` to create
`datasets/demo_training_data.csv`, then train with:

`python train.py --data datasets/demo_training_data.csv`

This generated file is synthetic and its labels are rule-derived. It exists only
to verify that the training and application pipeline runs. Its test accuracy is
not evidence of real-world threat-detection performance and must not be reported
as project results.
