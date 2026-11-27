"""arena-llm: ARENA Flower / FlowerTune app for simulating LLM fine-tuning."""

import os
import re
from datetime import datetime
from logging import INFO, WARNING

from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord
from flwr.common.config import unflatten_dict
from flwr.common.logger import log
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg, FedAvgM, FedMedian, FedProx
from omegaconf import DictConfig, OmegaConf
from peft import get_peft_model_state_dict, set_peft_model_state_dict

from arena_fedllm.dataset import replace_keys
from arena_fedllm.models import get_model
from arena_fedllm.fedavgopt import FedAvgOpt

# Create ServerApp
app = ServerApp()


@app.main()
def main(grid: Grid, context: Context) -> None:
    """Main entry point for the ServerApp."""
    # Create output directory given current timestamp
    current_time = datetime.now()
    folder_name = current_time.strftime("%Y-%m-%d_%H-%M-%S")
    save_path = os.path.join(os.getcwd(), f"results/{folder_name}")
    os.makedirs(save_path, exist_ok=True)

    # Read from config
    cfg = DictConfig(replace_keys(unflatten_dict(context.run_config)))
    num_rounds = int(cfg.num_server_rounds)

    # Get initial model weights
    init_model = get_model(cfg.model)
    arrays = ArrayRecord(get_peft_model_state_dict(init_model))

    # Define strategy
    strategy_name = str(cfg.strategy.name)
    strategy_kwargs = {
        "fraction_train": cfg.strategy.fraction_train,
        "fraction_evaluate": cfg.strategy.fraction_evaluate,
    }

    if strategy_name == "Federated Averaging" or strategy_name == "FedAvg":
        strategy = FedAvg(**strategy_kwargs)
    elif strategy_name == "FedMedian":
        strategy = FedMedian(**strategy_kwargs)
    elif strategy_name == "FedAvgM":
        strategy = FedAvgM(
            **strategy_kwargs,
            server_learning_rate=cfg.strategy.fedavgm.server_learning_rate,
            server_momentum=cfg.strategy.fedavgm.server_momentum,
        )
    elif strategy_name == "FedProx":
        strategy = FedProx(
            **strategy_kwargs,
            proximal_mu=cfg.strategy.fedprox.mu,
        )
    elif strategy_name == "FedAvgOpt":
        strategy = FedAvgOpt(**strategy_kwargs)
    else:
        strategy = FedAvg(**strategy_kwargs)

    # Optional: MLflow experiment tracking + global LoRA adapter registry
    strategy = wrap_with_mlflow(strategy, cfg, context, init_model, f"{strategy_name}-{folder_name}")

    # Start strategy:
    strategy.start(
        grid=grid,
        initial_arrays=arrays,
        train_config=ConfigRecord({"save_path": save_path}),
        num_rounds=num_rounds,
        evaluate_fn=get_evaluate_fn(
            cfg.model, cfg.train.save_every_round, num_rounds, save_path
        ),
    )


# Function user for saving global model checkpoints
def get_evaluate_fn(model_cfg, save_every_round, total_round, save_path):
    """Return an evaluation function for saving global model."""

    def evaluate(server_round: int, arrays: ArrayRecord) -> MetricRecord:
        # Save model
        if server_round != 0 and (
            server_round == total_round or server_round % save_every_round == 0
        ):
            # Init model
            model = get_model(model_cfg)
            set_peft_model_state_dict(model, arrays.to_torch_state_dict())

            model.save_pretrained(f"{save_path}/peft_{server_round}")

        return MetricRecord()

    return evaluate


# ---------------------------------------------------------------------------
# MLflow tracking + model registry (EOSC-ARENA WP4, see arena_fedllm/mlflow_tracking)
# ---------------------------------------------------------------------------
_FALSE = ("false", "0", "no", "off")


def _flatten(d, prefix=""):
    """Flatten a nested dict into {"a.b.c": value} with scalar values only."""
    out = {}
    for key, value in d.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(_flatten(value, f"{name}."))
        elif isinstance(value, (bool, int, float, str)) and value != "":
            out[name] = value
    return out


def _default_model_name(base_model: str) -> str:
    """Registry name derived from the base model, e.g. arena-fedllm-smollm2-1-7b-instruct-lora."""
    slug = re.sub(r"[^a-z0-9]+", "-", base_model.split("/")[-1].lower()).strip("-")
    return f"arena-fedllm-{slug}-lora"


def wrap_with_mlflow(strategy, cfg, context, init_model, run_label):
    """Wrap `strategy` with fl_mlflow.flower.MLflowStrategy if MLflow is configured.

    Enabled when MLFLOW_ENABLED=true, or MLFLOW_ENABLED=auto (default) and
    MLFLOW_TRACKING_URI is set (AI4EOSC deployments set it automatically).
    Without MLflow configured, or if `mlflow` is not installed, the app runs unchanged.
    """
    mcfg = cfg.get("mlflow")
    if mcfg is None:
        return strategy
    uri = str(mcfg.get("tracking_uri") or "").strip()
    enabled = str(mcfg.get("enabled", "auto")).strip().lower()
    if enabled in _FALSE or (enabled == "auto" and not uri):
        log(INFO, "MLflow disabled (set MLFLOW_TRACKING_URI or MLFLOW_ENABLED=true to enable)")
        return strategy
    if not hasattr(strategy, "start"):
        log(WARNING, "MLflow: %s has no message-API start(); running without MLflow",
            type(strategy).__name__)
        return strategy
    try:
        import mlflow  # noqa: F401
    except ImportError:
        log(WARNING, "MLflow enabled but the `mlflow` package is not installed; running without MLflow")
        return strategy
    from arena_fedllm.mlflow_tracking import (
        MLflowStrategy,
        peft_adapter_artifacts,
        peft_version_tags,
    )

    base_model = str(cfg.model.name)
    peft_cfg = init_model.peft_config["default"]
    dataset = os.path.basename(str(cfg.dataset.name))
    resolved = OmegaConf.to_container(cfg, resolve=True)
    params = {k: v for k, v in _flatten(resolved).items() if not k.startswith("mlflow.")}

    model_name = str(mcfg.get("model_name") or "").strip() or _default_model_name(base_model)
    log(INFO, "MLflow: tracking=%s experiment=%s registered model=%s",
        uri or "(default)", mcfg.experiment, model_name)

    return MLflowStrategy(
        strategy,
        tracking_uri=uri or None,
        experiment_name=str(mcfg.experiment),
        run_name=str(mcfg.get("run_name") or "").strip() or run_label,
        registered_model_name=model_name,
        monitor_metric=str(mcfg.monitor),
        monitor_source=str(mcfg.monitor_source),
        mode=str(mcfg.monitor_mode),
        log_client_metrics=str(mcfg.get("log_client_metrics", "false")).lower() not in _FALSE,
        run_tags={
            "eosc-arena.wp": "WP4",
            "app": "arena-simulation-fedllm",
            "mode": "simulation",
            "llm.base_model": base_model,
            "dataset": dataset,
        },
        version_tags=peft_version_tags(
            peft_cfg,
            base_model_name=base_model,
            quantization=cfg.model.quantization,
            dataset=dataset,
        ),
        extra_params=params,
        artifacts_fn=peft_adapter_artifacts(peft_cfg, base_model_name=base_model),
        flower_run_id=getattr(context, "run_id", None),
    )
