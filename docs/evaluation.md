# Evaluating a detector before rollout

## Reproduce the policy check

Run from the repository root. The CSV path uses only the Python standard library. Include exactly two columns, label (0 benign, 1 attack) and score (probability assigned to attack). Do not include names, IP addresses or raw payloads. A score at the threshold counts as a positive prediction.

```sh
python -m src.evaluation.audit --csv examples/synthetic.csv --threshold .5 --min-recall .90 --max-far .05
```

After running the five-seed experiment, use NumPy outputs directly. This example evaluates one fitted model on one split.

```sh
python -m src.evaluation.audit \
  --npy data/processed/cicids2017/y_test.npy outputs/metrics/cicids2017/runs/seed_1/xgboost_probas.npy \
  --min-recall .90 --max-far .05 --conservative
```

Check that both vectors use the same row order and preprocessing version. Equal lengths alone cannot establish alignment. The fingerprint covers ordered numeric label-score pairs, not file metadata or provenance. Record the source hashes separately.

For an isolated CSV run, mount only the input directory.

```sh
docker build -f infra/Dockerfile.audit -t secpipeai-audit .
docker run --rm --read-only --network none --cap-drop ALL --security-opt no-new-privileges \
  --memory 256m --cpus 1 -v "$PWD/examples:/data:ro" secpipeai-audit \
  --csv /data/synthetic.csv --min-recall .90 --max-far .05
```

Exit 0 means both limits passed. Exit 1 indicates a policy miss with a valid report. Input validation errors return 2. Treat any nonzero result, missing report or unexpected schema as a hold for review.

## Design an independent replication

1. Before scoring, record the model commit, training window, site, feature schema, unit of analysis, acceptable misses and false alerts. Select thresholds on validation data. Freeze a separate test set.
2. Split by source or collection window where possible. Check overlap, duplicates and label leakage. Keep the same split across models. Fit imputation, scaling and encoders only on training data.
3. Include the dummy baseline. Report every seed and failed run. Repeating a fit on the same test rows measures variability across fits, not independent population samples.
4. Evaluate each approved site and time window separately. Report confusion counts and class prevalence. Use paired comparisons on matched rows. Predefine adjustments for multiple comparisons.
5. Replay in shadow mode, have reviewers label a sample including negative predictions and compare against the incumbent. Suspend promotion after a schema change, unexplained drift or budget breach. Keep a tested rollback model.

## Interpret the report

Recall divides true positives by all attacks. False alarm rate divides false positives by all benign examples. Precision is undefined if there are no predicted positives. The Brier score is mean squared probability error, with smaller values preferred.

Conservative mode compares the lower recall and upper false alarm bounds of separate two-sided 95% Wilson intervals with the policy limits. The intervals assume independent observations. They do not provide simultaneous coverage across metrics, sites or models. For correlated flows, aggregate or resample independent capture blocks and document the design before making deployment claims.

In the synthetic example, four benign rows with zero false alerts still give an upper bound near 49%. A small perfect sample cannot establish a 5% false alarm budget. Thresholds here are illustrations. The archived benchmark predates this audit tool.

## Credit and handoff

Cite Nihal Singh, SecPipeAI, the [archive](https://doi.org/10.5281/zenodo.18766118) and the specific source commit. Record the run environment, policy JSON, data approvals, deviations and negative results. Cite each dataset separately under its own terms. Share only reviewed aggregate results.
