# 0005. Prediction drift reference per champion version

Status: accepted

## Context

Prediction drift compares the current batch's predicted RUL with a reference.
A fixed reference built from training data does not work. Batch predictions come
from the model that is live at that time, and a different champion can produce
a different distribution. When that happens the monitor reports drift that is
really a model change. An early version reported a mean shift of 85 cycles for
this reason.

## Decision

Keep one prediction reference per champion version, in
`data/reference/prediction_reference.json`:

- The first batch scored by a champion version becomes that version's reference.
- Later batches are compared with the reference for the same version.
- When the champion version changes, the reference is reset and the monitoring
  report says "reference established" or "champion changed" in its notes.

## Alternatives considered

- **Fixed reference from training predictions.** Compares a live population with
  a different one and produces false alarms after every model change.
- **No prediction reference.** Removes the false alarms but also removes the
  ability to detect a shift in the model's output.
- **Compare with the previous batch.** Detects sudden changes but misses slow
  drift.

## Consequences

- Prediction drift measures change within one model version. It does not claim
  to measure accuracy. Accuracy needs delayed ground truth, which this project
  does not have in production.
- The first batch after each promotion sets the baseline and cannot raise a
  drift alert.
