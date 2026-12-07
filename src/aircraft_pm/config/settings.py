"""Typed application settings loaded from environment variables."""

from __future__ import annotations

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

Subset = Literal["FD001", "FD002", "FD003", "FD004"]


class Settings(BaseSettings):
    """Application settings. Values come from the environment or `.env`."""

    model_config = SettingsConfigDict(
        env_prefix="AIRCRAFT_PM_",
        env_file=".env",
        extra="ignore",
    )

    env: str = Field(default="local")
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    seed: int = Field(default=42, ge=0)
    data_subset: Subset = "FD001"
    data_dir: str = "./data"
    reports_dir: str = "./reports"
    registered_model_name: str = "aircraft-pm-rul"
    champion_alias: str = "champion"
    # How often the API checks the registry for a new champion version.
    champion_poll_seconds: float = Field(default=30.0, gt=0)
    # Container image identity, set by `make up` / `make api` from the local image
    # ID (the content digest of the built image). "unknown" outside Docker.
    image_digest: str = Field(
        default="unknown", validation_alias="AIRCRAFT_PM_IMAGE_DIGEST"
    )
    mlflow_tracking_uri: str = Field(
        default="http://localhost:5000", validation_alias="MLFLOW_TRACKING_URI"
    )
