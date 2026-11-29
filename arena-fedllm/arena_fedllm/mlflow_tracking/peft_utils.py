# Vendored from the EOSC-ARENA WP4 `fl-mlflow` package (v0.1.0, Apache-2.0).
# Keep in sync with upstream rather than editing here.
"""Helpers for federated LoRA / PEFT fine-tuning of LLMs.

In federated LoRA only the adapter weights are exchanged and aggregated, so the
registered "global model" is a PEFT adapter. These helpers make each registered
version self-describing and directly loadable:

* :func:`peft_adapter_artifacts` stores the aggregated adapter in Hugging Face
  PEFT format (``adapter_config.json`` + ``adapter_model.safetensors``) inside the
  registered model, next to the framework-agnostic ``weights.npz``. Building
  it does **not** load the base LLM on the server.
* :func:`peft_version_tags` records the base model, quantisation and LoRA
  hyper-parameters as model-version tags (an adapter is useless without them).
* :func:`load_peft_adapter` downloads a registered version and returns the
  local adapter folder, ready for ``PeftModel.from_pretrained(base, folder)``.

Example (Flower ServerApp)::

    peft_cfg = init_model.peft_config["default"]
    strategy = MLflowStrategy(
        FedAvg(...), registered_model_name="eosc-arena-wp4-fedllm-smollm2",
        monitor_metric="train_loss", monitor_source="train", mode="min",
        artifacts_fn=peft_adapter_artifacts(peft_cfg, base_model_name=model_name),
        version_tags=peft_version_tags(peft_cfg, base_model_name=model_name, quantization=4),
    )
"""

from __future__ import annotations

import enum
import glob
import json
import os
from typing import Any, Callable, Dict, Mapping, Optional

import numpy as np

ADAPTER_DIR = "peft_adapter"
ADAPTER_CONFIG = "adapter_config.json"
ADAPTER_WEIGHTS = "adapter_model.safetensors"


def _jsonable(value: Any) -> Any:
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, (set, frozenset, tuple)):
        return sorted(_jsonable(v) for v in value) if isinstance(value, (set, frozenset)) else [
            _jsonable(v) for v in value]
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def peft_config_dict(peft_config: Any) -> Dict[str, Any]:
    """``LoraConfig`` (or a plain dict) -> JSON-serialisable dict as PEFT saves it."""
    if hasattr(peft_config, "to_dict"):
        raw = peft_config.to_dict()
    elif isinstance(peft_config, Mapping):
        raw = dict(peft_config)
    else:
        raw = dict(vars(peft_config))
    return _jsonable(raw)


def _save_safetensors(weights: Mapping[str, np.ndarray], path: str) -> None:
    arrays = {k: np.ascontiguousarray(v) for k, v in weights.items()}
    try:
        from safetensors.numpy import save_file
    except ImportError as err:  # safetensors ships with transformers/peft
        raise ImportError("peft_adapter_artifacts needs the 'safetensors' package") from err
    save_file(arrays, path, metadata={"format": "pt"})


def write_peft_adapter(weights: Mapping[str, np.ndarray], peft_config: Any, out_dir: str,
                       base_model_name: Optional[str] = None) -> str:
    """Write ``weights`` (from ``get_peft_model_state_dict``) as a PEFT adapter folder."""
    os.makedirs(out_dir, exist_ok=True)
    config = peft_config_dict(peft_config)
    if base_model_name:
        config["base_model_name_or_path"] = base_model_name
    config["inference_mode"] = True  # as PeftModel.save_pretrained writes it
    with open(os.path.join(out_dir, ADAPTER_CONFIG), "w") as f:
        json.dump(config, f, indent=2, sort_keys=True)
    _save_safetensors(weights, os.path.join(out_dir, ADAPTER_WEIGHTS))
    return out_dir


def peft_adapter_artifacts(peft_config: Any, base_model_name: Optional[str] = None,
                           name: str = ADAPTER_DIR) -> Callable[[Mapping[str, np.ndarray], str], Dict[str, str]]:
    """``artifacts_fn`` for :class:`GlobalModelRegistry` / ``MLflowStrategy``.

    The config is captured once (call it with ``model.peft_config["default"]``),
    so later registrations never need the base model.
    """
    config = peft_config_dict(peft_config)

    def build(weights: Mapping[str, np.ndarray], tmp_dir: str) -> Dict[str, str]:
        return {name: write_peft_adapter(weights, config, os.path.join(tmp_dir, name), base_model_name)}

    return build


def peft_version_tags(peft_config: Any, base_model_name: Optional[str] = None,
                      quantization: Optional[Any] = None, **extra: Any) -> Dict[str, str]:
    """Model-version tags describing the adapter (base model, LoRA hyper-parameters)."""
    cfg = peft_config_dict(peft_config)
    tags: Dict[str, Any] = {
        "llm.base_model": base_model_name or cfg.get("base_model_name_or_path"),
        "llm.quantization_bits": quantization,
        "peft.type": cfg.get("peft_type"),
        "peft.task_type": cfg.get("task_type"),
        "peft.r": cfg.get("r"),
        "peft.lora_alpha": cfg.get("lora_alpha"),
        "peft.lora_dropout": cfg.get("lora_dropout"),
        "peft.target_modules": ",".join(cfg["target_modules"]) if isinstance(cfg.get("target_modules"), list)
        else cfg.get("target_modules"),
    }
    try:
        import peft

        tags["peft.version"] = peft.__version__
    except Exception:
        pass
    tags.update(extra)
    return {k: str(v) for k, v in tags.items() if v is not None}


def load_peft_adapter(model_uri: str) -> str:
    """Download a registered version and return the local PEFT adapter folder.

    >>> from peft import PeftModel
    >>> folder = load_peft_adapter("models:/eosc-arena-wp4-fedllm-smollm2@champion")
    >>> model = PeftModel.from_pretrained(base_model, folder)
    """
    import mlflow

    local = mlflow.artifacts.download_artifacts(artifact_uri=model_uri)
    hits = glob.glob(os.path.join(local, "**", ADAPTER_CONFIG), recursive=True)
    if not hits:
        raise FileNotFoundError(f"No {ADAPTER_CONFIG} in {model_uri}; was it registered with peft_adapter_artifacts?")
    return os.path.dirname(hits[0])
