# 0004. Registry-watching API with hot swap

Status: accepted

## Context

After a promotion or rollback, the API must serve the new champion. Restarting
the API for each change would mean downtime and manual steps, and the registry
is the source of truth for which version is live.

## Decision

The API polls the `champion` alias:

- While no model is loaded, it retries every 15 seconds.
- Once a model is loaded, it checks the alias every 30 seconds
  (`AIRCRAFT_PM_CHAMPION_POLL_SECONDS`).
- It loads a new model only when the alias points at a different version. The
  model is loaded by version number, not by alias.
- A failed load keeps the current model in service and logs the error.
- Readiness (`/health/ready`) returns 503 until a champion is loaded.

## Alternatives considered

- **Restart on every promotion.** Simple, but it needs operator action and
  causes downtime.
- **Registry webhook or message bus.** Pushes changes immediately, but needs a
  second service that is not part of this project.
- **Look up the alias on every request.** Always current, but adds a registry
  call to each prediction and makes latency depend on MLflow.

## Consequences

- A promotion or rollback reaches the API within one poll interval. The change
  is visible in `aircraft_pm_champion_switches_total`.
- The API keeps serving during an MLflow outage, using the last good model. The
  readiness alert fires only while no champion is loaded.
- Requests and changes can be out of step for up to one poll interval. That is
  acceptable here and is documented in the runbook.
