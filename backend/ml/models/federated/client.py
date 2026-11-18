"""
client.py — Federated client for CTI-GNN link prediction.

Each client wraps the centralized training and evaluation routines from
``ml.models.GNN.engine`` (``train_epoch`` and ``evaluate``) and runs
them on its own slice of the global training edges. The feature matrix,
label mappings, validation set, and test set are all SHARED references
to the centralized precomputed tensors.

This is the federation point: every client uses the centralized data
contract, but message-passing during local training is restricted to
its own slice of the training graph. FedAvg/FedProx aggregation
combines the per-client updates into a single global model.

Key invariants vs centralized:
    - Same x (feature matrix)                 ✓ shared reference
    - Same label_mappings                     ✓ shared reference
    - Same val_ei, test_ei, neg_ei, edge_features ✓ shared references
    - Same training algorithm                 ✓ engine.train_epoch
    - Same evaluation algorithm               ✓ engine.evaluate
    - Same loss configuration                 ✓ class weights / focal flags forwarded
    - Persistent AdamW across rounds          ✓ matches centralized's continuous
                                                optimizer trajectory; the model's
                                                parameter tensors keep their Python
                                                identity across load_state_dict()
                                                calls, so the optimizer's
                                                per-parameter state stays valid
                                                when the global parameters are
                                                loaded each round (cf. Reddi et al.
                                                2021, Adaptive Federated Optimization).
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from ml.models.GNN.engine import train_epoch, evaluate


# =============================================================================
# FederatedClient — pure-PyTorch logic, no Flower coupling
# =============================================================================


class FederatedClient:
    """
    Single federated client. Owns:
      * a slice of the global training edges (positives + paired negatives),
      * shared references to the global feature matrix x, val/test tensors,
        and label mappings,
      * a persistent local model and AdamW optimizer, both built once in
        ``__init__``. At the start of each round the global parameters are
        loaded into the model in place via ``load_state_dict``, which
        preserves the optimizer's per-parameter state (step, exp_avg,
        exp_avg_sq) across rounds. This matches centralized's continuous
        optimizer trajectory and removes one source of training-time
        asymmetry between the two regimes.

    The training and evaluation calls go through ``engine.train_epoch``
    and ``engine.evaluate`` so the per-client computation is bit-for-bit
    identical to centralized's per-epoch step on the same edges.
    """

    def __init__(
        self,
        client_id: int,
        client_data: Dict,
        label_mappings: Dict,
        model_cls,
        model_kwargs: Dict,
        # Optimizer + loss (forwarded to engine.train_epoch)
        learning_rate: float = 1e-3,
        weight_decay: float = 0.01,
        local_epochs: int = 4,
        use_class_weights: bool = True,
        use_focal_loss: bool = False,
        focal_gamma: float = 2.0,
        loss_weight_tp: float = 1.0,
        loss_weight_rel: float = 1.0,
        weight_cap: float = 5.0,
        weight_floor: float = 0.0,
        # Global class weights — broadcast from the server, computed ONCE
        # on the full training set in train_federated.py. When provided,
        # train_epoch skips its per-batch recomputation and uses these
        # tensors directly. Removes the per-slice asymmetry in which each
        # client trained against a slightly different loss function.
        # See engine.py:113-116 (the consumer side).
        class_weights_tp: Optional[torch.Tensor] = None,
        class_weights_rel: Optional[torch.Tensor] = None,
        # FedProx
        fedprox_mu: float = 0.0,
        # Hardware
        device: str = "cpu",
    ):
        self.client_id = client_id
        self.label_mappings = label_mappings
        self.model_cls = model_cls
        self.model_kwargs = model_kwargs

        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.local_epochs = local_epochs
        self.use_class_weights = use_class_weights
        self.use_focal_loss = use_focal_loss
        self.focal_gamma = focal_gamma
        self.loss_weight_tp = loss_weight_tp
        self.loss_weight_rel = loss_weight_rel
        self.weight_cap = weight_cap
        self.weight_floor = weight_floor
        self.fedprox_mu = fedprox_mu

        self.device = torch.device(device)

        # Pin all tensors. The shared ones (x, val/test) are references —
        # multiple clients holding the same reference is fine, no extra memory.
        self.x = client_data["x"]
        self.train_ei = client_data["train_ei"]
        self.train_et = client_data["train_et"]
        self.train_neg_ei = client_data["train_neg_ei"]
        self.train_pos_tp = client_data["train_pos_tp"]
        self.train_pos_rel = client_data["train_pos_rel"]
        self.train_neg_tp = client_data["train_neg_tp"]
        self.train_neg_rel = client_data["train_neg_rel"]
        self.train_pos_ef = client_data.get("train_pos_ef")
        self.train_neg_ef = client_data.get("train_neg_ef")

        self.val_ei = client_data["val_ei"]
        self.val_neg_ei = client_data["val_neg_ei"]
        self.val_pos_tp = client_data["val_pos_tp"]
        self.val_pos_rel = client_data["val_pos_rel"]
        self.val_neg_tp = client_data["val_neg_tp"]
        self.val_neg_rel = client_data["val_neg_rel"]
        self.val_pos_ef = client_data.get("val_pos_ef")
        self.val_neg_ef = client_data.get("val_neg_ef")

        self.test_ei = client_data["test_ei"]
        self.test_neg_ei = client_data["test_neg_ei"]
        self.test_pos_tp = client_data["test_pos_tp"]
        self.test_pos_rel = client_data["test_pos_rel"]
        self.test_neg_tp = client_data["test_neg_tp"]
        self.test_neg_rel = client_data["test_neg_rel"]
        self.test_pos_ef = client_data.get("test_pos_ef")
        self.test_neg_ef = client_data.get("test_neg_ef")

        self.num_train_samples = int(self.train_ei.shape[1])

        # Broadcast global class weights (computed by the server on the full
        # training set). Held on CPU; moved to device inside train_epoch.
        # When None, engine.train_epoch falls back to its per-batch
        # recomputation (the legacy per-slice behaviour).
        self.class_weights_tp = class_weights_tp
        self.class_weights_rel = class_weights_rel

        # ── Persistent model + optimizer across rounds ─────────────────────
        # Building these once (rather than per-round) means AdamW's first
        # and second moment estimates are retained between rounds, matching
        # centralized's continuous optimizer trajectory. The model's
        # parameter tensors keep their Python identity across
        # ``load_state_dict()`` calls, so the optimizer's per-parameter
        # state remains valid when the global parameters are loaded each
        # round. See Reddi et al. (2021), Adaptive Federated Optimization.
        self.model = self.model_cls(**self.model_kwargs).to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )

    # ---------------------------------------------------------------- helpers
    def _load_global_state(self, state_dict: OrderedDict) -> nn.Module:
        """
        Load server-broadcast parameters into the persistent model in place.

        ``load_state_dict`` copies tensor data into the existing parameter
        tensors rather than replacing the parameter objects, so the
        optimizer's per-parameter state (which is keyed by parameter
        identity) is preserved across rounds.

        Returns ``self.model`` so callers can keep a local ``model`` binding.
        """
        self.model.load_state_dict(state_dict)
        return self.model

    # Back-compat alias — keep old name so any external grep stays valid.
    # Internally we now always go through ``_load_global_state``.
    _build_model_from_state = _load_global_state

    # ------------------------------------------------------------------ fit
    def train_local(
        self,
        global_state_dict: OrderedDict,
        lr_override: Optional[float] = None,
    ) -> Tuple[OrderedDict, Dict, int]:
        """
        Run ``local_epochs`` of training on this client's slice using the
        centralized ``train_epoch``. Then evaluate on the SHARED validation
        set. Returns (updated_state_dict, metrics, num_train_samples).

        ``lr_override`` lets the server broadcast a per-round learning rate
        (e.g. cosine schedule). When None, the client's own
        ``self.learning_rate`` is used. The lr is applied by mutating the
        persistent optimizer's parameter groups in place, so AdamW's
        accumulated moment estimates are preserved across rounds.
        """
        model = self._load_global_state(global_state_dict)

        # ── Verification: optimizer is persistent AdamW ──────────────────
        # Round 1: state=0/N params, max_step=0, keys=[]
        # Round 2+: state=N/N params, max_step climbs by local_epochs each
        #           round, keys=['exp_avg', 'exp_avg_sq', 'step'] (AdamW
        #           fingerprint). If max_step resets to 0 between rounds,
        #           the optimizer is being rebuilt and the patch failed.
        if self.client_id == 0:
            opt = self.optimizer
            n_params = sum(1 for _ in self.model.parameters())
            n_state = len(opt.state)
            sample_keys = (
                sorted(next(iter(opt.state.values())).keys())
                if n_state > 0 else []
            )
            max_step = (
                max(int(s.get("step", 0)) for s in opt.state.values())
                if n_state > 0 else 0
            )
            print(f"  [opt-check] type={type(opt).__name__}  "
                  f"state={n_state}/{n_params} params  "
                  f"max_step={max_step}  keys={sample_keys}")

        # Update the persistent optimizer's lr in place rather than
        # rebuilding it. This preserves AdamW's first/second moment
        # estimates while still honoring the server's cosine schedule.
        lr_used = float(lr_override) if lr_override is not None else self.learning_rate
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr_used

        # FedProx anchor — frozen copy of global params (CPU stays cheap)
        global_params: Optional[List[torch.Tensor]] = None
        if self.fedprox_mu > 0.0:
            global_params = [p.detach().clone() for p in model.parameters()]

        # ── Local training (engine.train_epoch handles both heads) ─────────
        last_loss = float("nan")
        for _ in range(self.local_epochs):
            metrics = train_epoch(
                model,
                self.x, self.train_ei, self.train_et,
                self.train_pos_tp, self.train_pos_rel,
                self.train_neg_ei, self.train_neg_tp, self.train_neg_rel,
                self.optimizer, self.device,
                use_class_weights=self.use_class_weights,
                loss_weight_tp=self.loss_weight_tp,
                loss_weight_rel=self.loss_weight_rel,
                pos_edge_features=self.train_pos_ef,
                neg_edge_features=self.train_neg_ef,
                weight_cap=self.weight_cap,
                weight_floor=self.weight_floor,
                use_focal_loss=self.use_focal_loss,
                focal_gamma=self.focal_gamma,
                # Global (server-broadcast) class weights — engine.py uses
                # these directly when non-None, skipping its per-batch
                # recomputation. Equalises the centralized loss function
                # with the federated one.
                class_weights_tp=self.class_weights_tp,
                class_weights_rel=self.class_weights_rel,
            )
            last_loss = metrics["total_loss"]

            # FedProx proximal term — applied once per local epoch on top
            # of the standard step. Mirrors the reference FedProx update.
            if global_params is not None:
                prox = sum(
                    torch.sum((w - w0) ** 2)
                    for w, w0 in zip(model.parameters(), global_params)
                )
                prox_loss = (self.fedprox_mu / 2.0) * prox
                if prox_loss.requires_grad:
                    self.optimizer.zero_grad()
                    prox_loss.backward()
                    self.optimizer.step()

        # ── Local validation against the SHARED val set ─────────────────────
        val = self._evaluate(model, split="val")

        out_state = OrderedDict(
            {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        )
        return out_state, {
            "client_id": self.client_id,
            "train_loss_final": float(last_loss),
            "val": val,
            "num_train_edges": self.num_train_samples,
            "lr_used": float(lr_used),
        }, self.num_train_samples

    # ------------------------------------------------------------- evaluate
    def _evaluate(self, model: nn.Module, split: str) -> Dict:
        """
        Run centralized ``engine.evaluate`` against val or test tensors
        of THIS client. Message-passing for the encoder uses the client's
        OWN training edges (the federated cost view); val/test edges are
        the shared global sets.
        """
        if split == "val":
            eval_ei, neg_ei = self.val_ei, self.val_neg_ei
            pos_tp, pos_rel = self.val_pos_tp, self.val_pos_rel
            neg_tp, neg_rel = self.val_neg_tp, self.val_neg_rel
            pos_ef, neg_ef = self.val_pos_ef, self.val_neg_ef
        elif split == "test":
            eval_ei, neg_ei = self.test_ei, self.test_neg_ei
            pos_tp, pos_rel = self.test_pos_tp, self.test_pos_rel
            neg_tp, neg_rel = self.test_neg_tp, self.test_neg_rel
            pos_ef, neg_ef = self.test_pos_ef, self.test_neg_ef
        else:
            raise ValueError(f"split must be 'val' or 'test', got {split!r}")

        # ── DIAGNOSTIC: fingerprint each link in the eval chain ───────────
        # Used during the 2026-05-04 investigation to confirm per-client
        # slicing reaches the encoder. Set to True if you suspect the
        # historical fairness bug has resurfaced.
        _diag = False
        if _diag:
            ti_sum = int(self.train_ei.sum().item())
            ei_sum = int(eval_ei.sum().item())
            ne_sum = int(neg_ei.sum().item())
            try:
                model.eval()
                with torch.no_grad():
                    z_diag = model.encode(
                        self.x.to(self.device),
                        self.train_ei.to(self.device),
                        self.train_et.to(self.device),
                    )
                z_sum = float(z_diag.sum().item())
                z_std = float(z_diag.std().item())
                z_first = float(z_diag.flatten()[0].item())
                del z_diag
            except Exception as e:
                z_sum, z_std, z_first = float("nan"), float("nan"), float("nan")
                print(f"  [diag] client={self.client_id} encode failed: {e}")
            print(
                f"  [diag-pre]  client={self.client_id} split={split:<4} "
                f"train_ei.shape={tuple(self.train_ei.shape)} "
                f"train_ei.sum={ti_sum:>14d} "
                f"eval_ei.sum={ei_sum:>10d} neg_ei.sum={ne_sum:>10d} "
                f"z.sum={z_sum:+.4e} z.std={z_std:.4e} z[0]={z_first:+.4e}"
            )

        result = evaluate(
            model,
            self.x, self.train_ei, self.train_et, eval_ei,
            pos_tp, pos_rel, neg_ei, neg_tp, neg_rel,
            self.label_mappings, self.device,
            pos_edge_features=pos_ef,
            neg_edge_features=neg_ef,
        )
        if _diag:
            print(
                f"  [diag-post] client={self.client_id} split={split:<4} "
                f"tp_acc={float(result['type_pair']['accuracy']):.10f} "
                f"rel_acc={float(result['relation_type']['accuracy']):.10f} "
                f"joint={float(result['joint_accuracy']):.10f}"
            )
        return {
            "type_pair_accuracy": float(result["type_pair"]["accuracy"]),
            "relation_accuracy": float(result["relation_type"]["accuracy"]),
            "joint_accuracy": float(result["joint_accuracy"]),
        }

    def evaluate_val(self, global_state_dict: OrderedDict) -> Tuple[float, Dict]:
        """Evaluate the global model on the SHARED validation set."""
        model = self._load_global_state(global_state_dict)
        metrics = self._evaluate(model, split="val")
        # Use 1 - joint_accuracy as the loss surrogate for Flower aggregation
        loss = 1.0 - metrics["joint_accuracy"]
        return float(loss), metrics

    def evaluate_test(self, global_state_dict: OrderedDict) -> Dict:
        """Evaluate the global model on the SHARED test set."""
        model = self._load_global_state(global_state_dict)
        return self._evaluate(model, split="test")


# =============================================================================
# Flower NumPyClient adapter
# =============================================================================

try:
    import flwr as fl

    class FlowerClientAdapter(fl.client.NumPyClient):
        """
        Translates Flower's parameter list <-> PyTorch state_dict.

        Heavy data (edges, features, labels) lives in ``FederatedClient``.
        This adapter just feeds the global parameters in and pushes the
        updated parameters out.
        """

        def __init__(self, fed_client: FederatedClient):
            self.fed_client = fed_client
            tmp = fed_client.model_cls(**fed_client.model_kwargs)
            self._model_keys = list(tmp.state_dict().keys())
            del tmp

        def _params_to_state_dict(self, parameters) -> OrderedDict:
            return OrderedDict(
                {k: torch.tensor(v) for k, v in zip(self._model_keys, parameters)}
            )

        def get_parameters(self, config):
            model = self.fed_client.model_cls(**self.fed_client.model_kwargs)
            return [v.cpu().numpy() for v in model.state_dict().values()]

        def fit(self, parameters, config):
            sd = self._params_to_state_dict(parameters)
            # The server's on_fit_config_fn broadcasts a per-round "lr" when
            # using a cosine (or other) schedule. Fall back to the client's
            # own learning_rate when absent (e.g. legacy Flower configs).
            lr_override = None
            if isinstance(config, dict) and "lr" in config:
                try:
                    lr_override = float(config["lr"])
                except (TypeError, ValueError):
                    lr_override = None
            new_sd, metrics, num_samples = self.fed_client.train_local(
                sd, lr_override=lr_override
            )
            new_params = [v.cpu().numpy() for v in new_sd.values()]
            flat = {
                "client_id": float(metrics["client_id"]),
                "train_loss": metrics["train_loss_final"],
                "val_type_pair_accuracy": metrics["val"]["type_pair_accuracy"],
                "val_relation_accuracy": metrics["val"]["relation_accuracy"],
                "val_joint_accuracy": metrics["val"]["joint_accuracy"],
                "num_train_edges": float(metrics["num_train_edges"]),
                "lr_used": float(metrics.get("lr_used", 0.0)),
            }
            return new_params, num_samples, flat

        def evaluate(self, parameters, config):
            sd = self._params_to_state_dict(parameters)
            loss, val_metrics = self.fed_client.evaluate_val(sd)
            flat = {
                "type_pair_accuracy": val_metrics["type_pair_accuracy"],
                "relation_accuracy": val_metrics["relation_accuracy"],
                "joint_accuracy": val_metrics["joint_accuracy"],
            }
            return loss, self.fed_client.num_train_samples, flat

    HAS_FLOWER = True

except ImportError:
    HAS_FLOWER = False
    FlowerClientAdapter = None  # type: ignore
