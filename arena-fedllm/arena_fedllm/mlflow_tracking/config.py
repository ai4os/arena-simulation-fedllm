# Vendored from the EOSC-ARENA WP4 `fl-mlflow` package (v0.1.0, Apache-2.0).
# Keep in sync with upstream rather than editing here.
"""Connection settings for the MLflow server.

Credentials are never passed through code or job configs. MLflow reads them
from the environment itself:

- ``MLFLOW_TRACKING_URI``       e.g. https://mlflow.cloud.ai4eosc.eu
- ``MLFLOW_TRACKING_USERNAME``  AI4EOSC MLflow user
- ``MLFLOW_TRACKING_PASSWORD``  AI4EOSC MLflow password
  (or ``MLFLOW_TRACKING_TOKEN`` for token auth)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional


@dataclass
class MLflowSettings:
    tracking_uri: Optional[str] = None
    experiment_name: Optional[str] = None
    registered_model_name: Optional[str] = None
    run_name: Optional[str] = None

    @classmethod
    def from_env(cls, **overrides) -> "MLflowSettings":
        """Build settings from env vars; explicit (non-None) overrides win."""
        settings = cls(
            tracking_uri=os.environ.get("MLFLOW_TRACKING_URI"),
            experiment_name=os.environ.get("MLFLOW_EXPERIMENT_NAME"),
            registered_model_name=os.environ.get("FL_MLFLOW_MODEL_NAME"),
            run_name=os.environ.get("FL_MLFLOW_RUN_NAME"),
        )
        for key, value in overrides.items():
            if value is not None:
                setattr(settings, key, value)
        return settings

    def apply(self) -> None:
        """Point the MLflow fluent API at the configured server/experiment."""
        import mlflow

        if self.tracking_uri:
            mlflow.set_tracking_uri(self.tracking_uri)
        if self.experiment_name:
            mlflow.set_experiment(self.experiment_name)
