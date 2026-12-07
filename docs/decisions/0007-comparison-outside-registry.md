# 0007. Model-family comparison stays outside the registry protocol

Status: accepted

## Context

I wanted to compare Random Forest and LightGBM with the promoted HistGradient
Boosting model. If a new family went through the registry, it would also need to
be validated, tagged, and possibly promoted, which would mix a study with the
production path.

## Decision

The comparison, the capped-target experiment, and the cost benchmark are reports
under `reports/generated/`. They use the same split, features, and seed as the
registry protocol, but they never register a model or move the `champion` alias.

## Alternatives considered

- **Register every family as a candidate.** It would make the promotion history
  noisy, and a family that loses on one split could still be promoted by accident.
- **Only compare in a notebook.** It would not be reproducible from a `make`
  command.

## Consequences

- The promoted model is still HistGradientBoosting. Switching families needs a
  deliberate change to the training code and a new gate decision.
- The comparison numbers are based on 20 validation engines, so they are a sanity
  check and not a ranking. The model card says so.
