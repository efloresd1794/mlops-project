"""Run the prediction API locally: `python -m aircraft_pm.api`."""

from __future__ import annotations

import os

import uvicorn


def main() -> None:
    uvicorn.run(
        "aircraft_pm.api.app:app",
        host=os.environ.get("API_HOST", "127.0.0.1"),
        port=int(os.environ.get("API_PORT", "8000")),
        log_config=None,
    )


if __name__ == "__main__":
    main()
