# 0003. Trusted scikit-learn model serialization (skops)

Status: accepted

## Context

MLflow stores scikit-learn models with pickle. Loading a pickle runs code, so
loading an untrusted model file is unsafe. The API loads whatever champion the
registry points to, which makes the registry part of the trust boundary.

## Decision

Load models with skops, which refuses types it does not recognise. The
`HistGradientBoostingRegressor` uses the `TreePredictor` type, which skops
accepts as trusted for this project. Any other type causes the load to fail and
the model is not served.

## Alternatives considered

- **Plain pickle.** Simple, but it executes arbitrary code during load.
- **Allow-all skops trust.** Removes the check that the feature is meant to
  provide.

## Consequences

- The list of trusted types must be updated if the model class changes. A
  change of model family fails loudly instead of loading silently.
- The registry is still a trust boundary. Only promoted models, which pass the
  gates in [configs/quality_gates.yaml](../../configs/quality_gates.yaml), can
  become champion.
