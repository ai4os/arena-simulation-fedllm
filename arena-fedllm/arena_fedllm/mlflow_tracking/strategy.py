# Vendored from the EOSC-ARENA WP4 `fl-mlflow` package (v0.1.0, Apache-2.0).
# Keep in sync with upstream rather than editing here.
"""Built-in MLflow tracking and model registry for Flower (message API, flwr >= 1.21).

Wrap *any* Flower strategy (``FedAvg``, ``FedProx``, ``FedAdam``, custom
subclasses, ...) and call ``start`` exactly as you would on the strategy::

    from flwr.serverapp.strategy import FedAvg
    from arena_fedllm.mlflow_tracking import MLflowStrategy

    strategy = MLflowStrategy(
        FedAvg(fraction_train=0.5),
        experiment_name="eosc-arena-uc5-mri",
        registered_model_name="uc5-mri-contrast",
        monitor_metric="loss", mode="min",
    )
    result = strategy.start(grid=grid, initial_arrays=arrays, num_rounds=10,
                            evaluate_fn=global_evaluate)

What gets recorded in one MLflow run per Flower run:

* params  : strategy class + its scalar settings, ``num_rounds``, train/eval config
* metrics : ``train/<k>`` and ``eval/clientapp/<k>`` (aggregated, step = round),
            ``eval/serverapp/<k>`` (centralised ``evaluate_fn``),
            ``num_clients/train``, ``num_clients/train_failed``, ``num_clients/evaluate``
            (clients that replied per round), optionally ``client/<label>/train/<k>``
            and ``client/<label>/evaluate/<k>`` per client, where ``<label>`` is
            ``client_1``, ``client_2``, ... (mapping to Flower node ids is logged as params
            ``client_label.<label>`` and in ``fl_provenance.json``)
* artifact: ``fl_provenance.json`` (participants per round, weights hashes, ...)
* registry: final global model -> alias ``latest``; best monitored round ->
            alias ``best``; cross-run ``champion`` if the metric beats the holder.

The wrapper does not change the strategy's behaviour: it observes the
``aggregate_train`` / ``aggregate_evaluate`` results and ``evaluate_fn``
outputs through thin instance-level hooks that are removed after ``start``.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Iterable, Mapping, Optional, Union

import numpy as np

from .config import MLflowSettings
from .registry import (
    TAG_JOB_ID,
    TAG_NUM_CLIENTS,
    TAG_STRATEGY,
    TAG_FRAMEWORK_VERSION,
    GlobalModelRegistry,
    ModelBuilder,
    scalar_metrics,
    is_better,
    weights_sha256,
)

logger = logging.getLogger(__name__)

_SOURCES = ("serverapp", "clientapp", "train")


def arrayrecord_to_numpy(arrays: Any) -> "dict[str, np.ndarray]":
    """Convert a Flower ``ArrayRecord`` to an ordered ``{name: ndarray}`` dict (copied)."""
    if arrays is None:
        return {}
    try:
        return {str(k): np.array(v.numpy(), copy=True) for k, v in arrays.items()}
    except AttributeError:
        return {f"param_{i}": np.array(a, copy=True) for i, a in enumerate(arrays.to_numpy_ndarrays())}


def _flwr_version() -> Optional[str]:
    try:
        import flwr

        return getattr(flwr, "__version__", None)
    except Exception:
        return None


def _record_dict_metrics(reply: Any) -> "dict[str, float]":
    """Scalar metrics of all MetricRecords in a reply's RecordDict."""
    out: "dict[str, float]" = {}
    content = getattr(reply, "content", None)
    records = getattr(content, "metric_records", None) or {}
    for _, record in records.items():
        out.update(scalar_metrics(record))
    return out


def _reply_ok(reply: Any) -> bool:
    has_error = getattr(reply, "has_error", None)
    return not (callable(has_error) and has_error())


def _node_id(reply: Any) -> str:
    meta = getattr(reply, "metadata", None)
    return str(getattr(meta, "src_node_id", "unknown"))


class MLflowStrategy:
    """MLflow tracking + global-model registry around any Flower ``Strategy``.

    Parameters
    ----------
    strategy:
        The Flower strategy to run.
    experiment_name, run_name, tracking_uri:
        MLflow destination; default to ``MLFLOW_EXPERIMENT_NAME`` /
        ``FL_MLFLOW_RUN_NAME`` / ``MLFLOW_TRACKING_URI`` env vars.
    registered_model_name:
        Registry name; ``None`` (and no ``FL_MLFLOW_MODEL_NAME``) = tracking only.
    flavor, model_builder:
        How the global model is stored, see :class:`GlobalModelRegistry`.
    monitor_metric, monitor_source, mode:
        Metric that defines the "best" round and the cross-run champion.
        ``monitor_source`` is ``"serverapp"`` (``evaluate_fn``), ``"clientapp"``
        (aggregated federated evaluation) or ``"train"`` (aggregated training
        metrics, e.g. ``train_loss``; use when there is no evaluation, as in
        many LLM fine-tuning setups). Default: serverapp if ``evaluate_fn``
        is passed to ``start``, otherwise clientapp.
    register_best:
        Also register the best round (if it differs from the final round).
    log_client_metrics:
        Log per-client metrics as ``client/<label>/<phase>/<metric>``.
    client_label_fn:
        Optional ``fn(node_id: str, index: int) -> str`` to name clients; default
        ``client_<index>`` (1-based, in order of first appearance).
    run_tags, description:
        Extra MLflow run tags / description for the registered model.
    version_tags:
        Extra tags put on every registered model version (e.g. base LLM, LoRA
        config; see :func:`arena_fedllm.mlflow_tracking.peft_utils.peft_version_tags`).
    extra_params:
        Extra run parameters to log (e.g. model/dataset settings).
    artifacts_fn:
        Extra files stored inside each registered model (``flavor="weights"``),
        e.g. :func:`arena_fedllm.mlflow_tracking.peft_utils.peft_adapter_artifacts`.
    strict:
        If ``False`` (default) an unreachable MLflow server only logs an error
        and training runs without tracking. ``True`` fails fast instead.
    """

    def __init__(
        self,
        strategy: Any,
        *,
        experiment_name: Optional[str] = None,
        run_name: Optional[str] = None,
        tracking_uri: Optional[str] = None,
        registered_model_name: Optional[str] = None,
        flavor: str = "weights",
        model_builder: Union[ModelBuilder, str, None] = None,
        monitor_metric: Optional[str] = "loss",
        monitor_source: Optional[str] = None,
        mode: str = "min",
        register_best: bool = True,
        champion_alias: Optional[str] = "champion",
        log_client_metrics: bool = False,
        run_tags: Optional[Mapping[str, Any]] = None,
        description: Optional[str] = None,
        flower_run_id: Optional[Union[int, str]] = None,
        strict: bool = False,
        client_label_fn: Optional[Callable[[str, int], str]] = None,
        version_tags: Optional[Mapping[str, Any]] = None,
        extra_params: Optional[Mapping[str, Any]] = None,
        artifacts_fn: Optional[Callable] = None,
    ):
        if monitor_source is not None and monitor_source not in _SOURCES:
            raise ValueError(f"monitor_source must be one of {_SOURCES}")
        if mode not in ("min", "max"):
            raise ValueError("mode must be 'min' or 'max'")
        self.strategy = strategy
        self.settings = MLflowSettings.from_env(
            tracking_uri=tracking_uri,
            experiment_name=experiment_name,
            registered_model_name=registered_model_name,
            run_name=run_name,
        )
        self.monitor_metric = monitor_metric
        self.monitor_source = monitor_source
        self.mode = mode
        self.register_best = register_best
        self.log_client_metrics = log_client_metrics
        self.run_tags = dict(run_tags or {})
        self.flower_run_id = flower_run_id
        self.strict = strict
        self.client_label_fn = client_label_fn
        self.version_tags = dict(version_tags or {})
        self.extra_params = dict(extra_params or {})

        self.registry: Optional[GlobalModelRegistry] = None
        if self.settings.registered_model_name:
            self.registry = GlobalModelRegistry(
                self.settings.registered_model_name,
                flavor=flavor,
                model_builder=model_builder,
                description=description,
                champion_alias=champion_alias,
                tracking_uri=self.settings.tracking_uri,
                artifacts_fn=artifacts_fn,
            )
        self._reset_state()

    # ------------------------------------------------------------------ #
    @classmethod
    def from_context(cls, strategy: Any, context: Any, **kwargs) -> "MLflowStrategy":
        """Read MLflow options from the Flower ``Context.run_config``.

        Recognised ``[tool.flwr.app.config]`` keys in ``pyproject.toml``::

            mlflow-tracking-uri  = "https://mlflow.cloud.ai4eosc.eu"
            mlflow-experiment    = "eosc-arena-uc5"
            mlflow-run-name      = "fedavg-10r"
            mlflow-model-name    = "uc5-mri-contrast"
            mlflow-monitor       = "loss"
            mlflow-monitor-mode  = "min"
            mlflow-monitor-source = "serverapp"
        """
        cfg = dict(getattr(context, "run_config", {}) or {})
        mapping = {
            "mlflow-tracking-uri": "tracking_uri",
            "mlflow-experiment": "experiment_name",
            "mlflow-run-name": "run_name",
            "mlflow-model-name": "registered_model_name",
            "mlflow-monitor": "monitor_metric",
            "mlflow-monitor-mode": "mode",
            "mlflow-monitor-source": "monitor_source",
            "mlflow-strict": "strict",
        }
        for cfg_key, arg in mapping.items():
            value = cfg.get(cfg_key)
            if isinstance(value, str):
                value = value.strip()
            # empty string = "not set": fall back to env vars / defaults
            if value not in (None, "") and arg not in kwargs:
                kwargs[arg] = value
        kwargs.setdefault("flower_run_id", getattr(context, "run_id", None))
        return cls(strategy, **kwargs)

    def __getattr__(self, item):  # delegate everything else to the strategy
        if item == "strategy":
            raise AttributeError(item)
        return getattr(self.strategy, item)

    # ------------------------------------------------------------------ #
    def _reset_state(self) -> None:
        self._round_participants: "dict[int, dict[str, list[str]]]" = {}
        self._latest_arrays: Optional[Any] = None
        self._best: Optional["dict[str, Any]"] = None  # {round, value, weights, metrics}
        self._last_metrics: "dict[str, float]" = {}
        self._source: Optional[str] = None
        self._client_labels: "dict[str, str]" = {}  # node_id -> readable label

    def _log(self, metrics: Mapping[str, float], step: int) -> None:
        if not metrics:
            return
        import mlflow

        try:
            mlflow.log_metrics(dict(metrics), step=step)
        except Exception as err:  # never break training because of tracking
            logger.warning("MLflow log_metrics failed: %s", err)

    def _strategy_params(self, num_rounds: int, kwargs: Mapping[str, Any]) -> "dict[str, Any]":
        params: "dict[str, Any]" = {
            "strategy": type(self.strategy).__name__,
            "num_rounds": num_rounds,
        }
        for key, value in vars(self.strategy).items():
            if key.startswith("_") or callable(value):
                continue
            if isinstance(value, (bool, int, float, str)) or value is None:
                params[f"strategy.{key}"] = value
        for cfg_name in ("train_config", "evaluate_config"):
            cfg = kwargs.get(cfg_name)
            if cfg:
                for k, v in dict(cfg).items():
                    if isinstance(v, (bool, int, float, str)):
                        params[f"{cfg_name}.{k}"] = v
        for key in ("timeout",):
            if key in kwargs:
                params[key] = kwargs[key]
        for key, value in self.extra_params.items():
            params[str(key)] = value if isinstance(value, (bool, int, float, str)) else str(value)
        return params

    def _consider_best(self, server_round: int, metrics: Mapping[str, float], source: str) -> None:
        if source != self._source or not self.monitor_metric:
            return
        value = metrics.get(self.monitor_metric)
        if value is None:
            return
        if self._best is None or is_better(value, self._best["value"], self.mode):
            arrays = self._latest_arrays
            self._best = {
                "round": server_round,
                "value": float(value),
                "weights": arrayrecord_to_numpy(arrays) if arrays is not None else None,
                "metrics": dict(metrics),
            }

    def _label(self, reply: Any) -> str:
        """Readable, stable label for the client that sent ``reply``."""
        node = _node_id(reply)
        label = self._client_labels.get(node)
        if label is None:
            index = len(self._client_labels) + 1
            label = self.client_label_fn(node, index) if self.client_label_fn else f"client_{index}"
            self._client_labels[node] = label
            try:
                import mlflow

                mlflow.log_param(f"client_label.{label}", node)
            except Exception as err:
                logger.debug("could not log client label: %s", err)
        return label

    # ---------------------------------------------------------------- hooks
    def _install_hooks(self, evaluate_fn: Optional[Callable]) -> Optional[Callable]:
        strategy = self.strategy
        orig_train = strategy.aggregate_train
        orig_eval = strategy.aggregate_evaluate

        def aggregate_train(server_round: int, replies: Iterable[Any]):
            replies = list(replies)  # may be a generator; we read it twice
            ok = sorted((r for r in replies if _reply_ok(r)), key=_node_id)
            self._round_participants.setdefault(server_round, {})["train"] = [self._label(r) for r in ok]
            if self.log_client_metrics:
                for r in ok:
                    self._log(scalar_metrics(_record_dict_metrics(r), f"client/{self._label(r)}/train/"),
                              server_round)
            arrays, metrics = orig_train(server_round, replies)
            if arrays is not None:
                self._latest_arrays = arrays
            self._consider_best(server_round, scalar_metrics(metrics), "train")
            m = scalar_metrics(metrics, "train/")
            m["num_clients/train"] = float(len(ok))
            m["num_clients/train_failed"] = float(len(replies) - len(ok))
            self._log(m, server_round)
            return arrays, metrics

        def aggregate_evaluate(server_round: int, replies: Iterable[Any]):
            replies = list(replies)
            ok = [r for r in replies if _reply_ok(r)]
            self._round_participants.setdefault(server_round, {})["evaluate"] = [self._label(r) for r in ok]
            if self.log_client_metrics:
                for r in ok:
                    self._log(scalar_metrics(_record_dict_metrics(r), f"client/{self._label(r)}/evaluate/"),
                              server_round)
            metrics = orig_eval(server_round, replies)
            plain = scalar_metrics(metrics)
            m = scalar_metrics(plain, "eval/clientapp/")
            m["num_clients/evaluate"] = float(len(ok))
            self._log(m, server_round)
            self._last_metrics.update(m)
            self._consider_best(server_round, plain, "clientapp")
            return metrics

        strategy.aggregate_train = aggregate_train
        strategy.aggregate_evaluate = aggregate_evaluate

        if evaluate_fn is None:
            return None

        def wrapped_evaluate_fn(server_round: int, arrays: Any):
            metrics = evaluate_fn(server_round, arrays)
            plain = scalar_metrics(metrics)
            m = scalar_metrics(plain, "eval/serverapp/")
            self._log(m, server_round)
            self._last_metrics.update(m)
            self._latest_arrays = arrays  # the global model that was just evaluated
            self._consider_best(server_round, plain, "serverapp")
            return metrics

        return wrapped_evaluate_fn

    def _remove_hooks(self) -> None:
        for name in ("aggregate_train", "aggregate_evaluate"):
            self.strategy.__dict__.pop(name, None)

    # ---------------------------------------------------------------- start
    def start(self, grid: Any, initial_arrays: Any, num_rounds: int = 3, **kwargs) -> Any:
        """Run ``strategy.start`` inside an MLflow run, then register the global model."""
        import mlflow

        self._reset_state()
        evaluate_fn = kwargs.pop("evaluate_fn", None)
        self._source = self.monitor_source or ("serverapp" if evaluate_fn else "clientapp")
        self._latest_arrays = initial_arrays

        tags = {
            "fl.framework": "flower",
            TAG_FRAMEWORK_VERSION: _flwr_version(),
            TAG_STRATEGY: type(self.strategy).__name__,
            TAG_JOB_ID: self.flower_run_id,
            **self.run_tags,
        }
        tags = {k: str(v) for k, v in tags.items() if v is not None}

        try:
            self.settings.apply()
            started_here = mlflow.active_run() is None
            run = mlflow.start_run(run_name=self.settings.run_name, nested=not started_here, tags=tags)
        except Exception as err:
            msg = f"MLflow unavailable at {self.settings.tracking_uri or 'default URI'}: {err}"
            if "403" in str(err) and ":5000" in str(self.settings.tracking_uri):
                msg += (" -- on macOS port 5000 is used by the AirPlay Receiver; run the MLflow "
                        "server on another port (e.g. 5001) or disable AirPlay Receiver.")
            if self.strict:
                raise RuntimeError(msg) from err
            logger.error("%s. Continuing WITHOUT MLflow tracking/registry (strict=False).", msg)
            if evaluate_fn is not None:
                kwargs["evaluate_fn"] = evaluate_fn
            return self.strategy.start(grid=grid, initial_arrays=initial_arrays,
                                       num_rounds=num_rounds, **kwargs)
        status = "FINISHED"
        t0 = time.time()
        try:
            try:
                mlflow.log_params(self._strategy_params(num_rounds, kwargs))
            except Exception as err:
                logger.warning("MLflow log_params failed: %s", err)

            wrapped_eval = self._install_hooks(evaluate_fn)
            if wrapped_eval is not None:
                kwargs["evaluate_fn"] = wrapped_eval
            try:
                result = self.strategy.start(
                    grid=grid, initial_arrays=initial_arrays, num_rounds=num_rounds, **kwargs
                )
            finally:
                self._remove_hooks()

            final_arrays = getattr(result, "arrays", None) or self._latest_arrays
            try:
                mlflow.log_metric("fl/duration_s", time.time() - t0)
                self._finalize(run.info.run_id, final_arrays, num_rounds)
            except Exception as err:  # training succeeded; don't lose the Result
                logger.error("MLflow finalisation failed: %s", err)
            return result
        except BaseException:
            status = "FAILED"
            raise
        finally:
            mlflow.end_run(status=status)

    # ------------------------------------------------------------- finalize
    def _finalize(self, run_id: str, final_arrays: Any, num_rounds: int) -> None:
        final_weights = arrayrecord_to_numpy(final_arrays)
        last_round = max(self._round_participants, default=num_rounds)
        n_clients = len(set().union(*[set(v.get("train", [])) for v in self._round_participants.values()])) \
            if self._round_participants else None

        provenance: "dict[str, Any]" = {
            "framework": "flower",
            "framework_version": _flwr_version(),
            "strategy": type(self.strategy).__name__,
            "flower_run_id": self.flower_run_id,
            "mlflow_run_id": run_id,
            "num_rounds": num_rounds,
            "rounds_completed": last_round,
            "participants": {str(k): v for k, v in sorted(self._round_participants.items())},
            "client_labels": {label: node for node, label in self._client_labels.items()},
            "unique_train_clients": n_clients,
            "monitor": {"metric": self.monitor_metric, "source": self._source, "mode": self.mode},
            "final_weights_sha256": weights_sha256(final_weights) if final_weights else None,
        }
        best = self._best
        if best is not None:
            provenance["best"] = {"round": best["round"], "value": best["value"],
                                  "weights_sha256": weights_sha256(best["weights"]) if best["weights"] else None}
            import mlflow

            with_prefix = f"best/{self._source}/{self.monitor_metric}"
            mlflow.log_metric(with_prefix, best["value"])
            mlflow.log_metric("best/round", best["round"])

        registered: "dict[str, Any]" = {}
        trained = any(v.get("train") for v in self._round_participants.values())
        provenance["successful_train_rounds"] = sum(1 for v in self._round_participants.values() if v.get("train"))
        if self.registry is not None and final_weights and not trained:
            logger.warning("No client finished a training round: global model NOT registered "
                           "(it would be the untrained initial model)")
            registered["skipped"] = "no successful training round"
        elif self.registry is not None and final_weights:
            common_tags = {TAG_STRATEGY: type(self.strategy).__name__,
                           TAG_JOB_ID: self.flower_run_id, TAG_NUM_CLIENTS: n_clients,
                           TAG_FRAMEWORK_VERSION: _flwr_version(), **self.version_tags}
            same = best is not None and best["weights"] is not None and \
                weights_sha256(best["weights"]) == weights_sha256(final_weights)
            final_aliases = ["latest"] + (["best"] if same else [])
            final_metrics = dict(self._last_metrics)
            if same:
                final_metrics.update(best["metrics"])
            try:
                mv = self.registry.register(
                    weights=final_weights, fl_framework="flower", run_id=run_id,
                    round_num=last_round, num_rounds=num_rounds, kind="final",
                    metrics=final_metrics, aliases=final_aliases, tags=common_tags,
                    description=f"Flower {type(self.strategy).__name__} global model after round {last_round}",
                )
                registered["final"] = mv.version
                champion_version, champion_value = (mv.version, best["value"]) if same and best else (None, None)

                if best is not None and not same and best["weights"] and self.register_best:
                    mv_best = self.registry.register(
                        weights=best["weights"], fl_framework="flower", run_id=run_id,
                        round_num=best["round"], num_rounds=num_rounds, kind="best",
                        metrics=best["metrics"], aliases=["best"], tags=common_tags,
                        description=(f"Best global model (round {best['round']}, "
                                     f"{self._source} {self.monitor_metric}={best['value']:.6g})"),
                    )
                    registered["best"] = mv_best.version
                    champion_version, champion_value = mv_best.version, best["value"]

                if champion_version is not None and self.monitor_metric:
                    if self.registry.promote_champion(champion_version, self.monitor_metric,
                                                      champion_value, self.mode):
                        registered["champion"] = champion_version
            except Exception as err:
                logger.error("Registering the global model in MLflow failed: %s", err)
                registered["error"] = repr(err)

        provenance["registry"] = {"model_name": self.settings.registered_model_name, **registered}
        try:
            GlobalModelRegistry.log_provenance(provenance)
        except Exception as err:
            logger.warning("Could not log provenance: %s", err)
