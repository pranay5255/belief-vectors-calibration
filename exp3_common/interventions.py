"""Audited linear probing, float64 closed-form LEACE, published steering methods, and loop-safe fold hooks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from .models import get_backbone_modules, get_input_device
from .stats import SEED


# =============================================================================
# 1. ISOTROPIC SCALAR-RMS PROBING & OUTLIER-TRIMMED RESIDUAL RMS
# =============================================================================
def compute_layer_rms_trimmed(X: np.ndarray, drop_top1_coord: bool = True) -> float:
    """Compute centered residual RMS, optionally trimming the top-1 outlier coordinate.

    Critical for Gemma-3 / Gemma-4 where 1 massive-activation coordinate holds >90% of L2 energy.
    """
    X64 = X.astype(np.float64, copy=False)
    Xc = X64 - X64.mean(axis=0, keepdims=True)
    if drop_top1_coord and Xc.shape[1] > 4:
        col_energy = np.mean(Xc * Xc, axis=0)
        top1 = int(np.argmax(col_energy))
        total_sq = np.sum(Xc * Xc, axis=1) - (Xc[:, top1] ** 2)
        return float(np.sqrt(max(float(np.mean(total_sq)), 1e-12)))
    return float(np.sqrt(max(float(np.mean(np.sum(Xc * Xc, axis=1))), 1e-12)))


def fit_isotropic_probe(X: np.ndarray, y: np.ndarray, C: float = 1.0) -> dict[str, Any]:
    """L2 logistic probe under isotropic scalar-RMS scaling (preserves Euclidean angles)."""
    X64 = X.astype(np.float64, copy=False)
    mu = X64.mean(axis=0)
    Xc = X64 - mu
    rms = float(np.sqrt(np.mean(np.sum(Xc * Xc, axis=1)))) + 1e-8
    Xs = Xc / rms
    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=1000, solver="lbfgs")
    clf.fit(Xs, y.astype(int))
    w = clf.coef_[0].astype(np.float64)
    b = float(clf.intercept_[0])
    w_norm = float(np.linalg.norm(w)) + 1e-12
    return {"mu": mu, "rms": rms, "w": w, "b": b, "w_unit": w / w_norm}


def score_isotropic_probe(probe: dict[str, Any], X: np.ndarray) -> np.ndarray:
    Xs = (X.astype(np.float64, copy=False) - probe["mu"]) / probe["rms"]
    return Xs @ probe["w"] + probe["b"]


def fit_diffmean(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return unit DiffMean vector `(mu_+ - mu_-) / ||mu_+ - mu_-||`."""
    X64 = X.astype(np.float64, copy=False)
    yb = y.astype(int) == 1
    mu_pos = X64[yb].mean(axis=0)
    mu_neg = X64[~yb].mean(axis=0)
    diff = mu_pos - mu_neg
    return diff / (float(np.linalg.norm(diff)) + 1e-12)


def cv_probe_auroc(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
    C: float = 1.0,
) -> tuple[float, np.ndarray]:
    """Strict entity-grouped cross-validated AUROC and out-of-fold logits."""
    y_int = np.asarray(y, dtype=int)
    if len(np.unique(y_int)) < 2:
        return float("nan"), np.zeros(len(y_int), dtype=np.float64)
    min_c = int(min(np.bincount(y_int)))
    k = min(n_splits, min_c, len(np.unique(groups)))
    if k < 2:
        return float("nan"), np.zeros(len(y_int), dtype=np.float64)
    sgkf = StratifiedGroupKFold(n_splits=k)
    oof = np.zeros(len(y_int), dtype=np.float64)
    for tr, va in sgkf.split(X, y_int, groups):
        p = fit_isotropic_probe(X[tr], y_int[tr], C=C)
        oof[va] = score_isotropic_probe(p, X[va])
    return float(roc_auc_score(y_int, oof)), oof


def orthogonalize_against(
    v: np.ndarray,
    refs: list[np.ndarray],
    allow_fallback: bool = False,
) -> tuple[np.ndarray, float]:
    """Gram-Schmidt project unit vector `v` orthogonal to `span(refs)`."""
    basis: list[np.ndarray] = []
    for r in refs:
        rb = np.asarray(r, dtype=np.float64).copy()
        for b in basis:
            rb = rb - float(np.dot(rb, b)) * b
        nr = float(np.linalg.norm(rb))
        if nr > 1e-10:
            basis.append(rb / nr)

    v_unit = np.asarray(v, dtype=np.float64).copy()
    v_unit = v_unit / max(float(np.linalg.norm(v_unit)), 1e-12)
    vp = v_unit.copy()
    for b in basis:
        vp = vp - float(np.dot(vp, b)) * b
    resid = float(np.linalg.norm(vp))
    if resid < 1e-10:
        if allow_fallback:
            return v_unit, 0.0
        raise RuntimeError("Gram-Schmidt orthogonalization collapsed to zero.")
    return vp / resid, resid


def random_orthogonal_unit(d: int, forbidden: list[np.ndarray], seed: int) -> np.ndarray:
    """Draw a deterministic unit vector in R^d strictly orthogonal to all `forbidden` vectors."""
    basis: list[np.ndarray] = []
    for f in forbidden:
        fb = np.asarray(f, dtype=np.float64).copy()
        for b in basis:
            fb = fb - float(np.dot(fb, b)) * b
        nf = float(np.linalg.norm(fb))
        if nf > 1e-10:
            basis.append(fb / nf)

    rng = np.random.default_rng(seed)
    for _ in range(16):
        rv = rng.standard_normal(d)
        for b in basis:
            rv = rv - float(np.dot(rv, b)) * b
        nr = float(np.linalg.norm(rv))
        if nr > 1e-6:
            return rv / nr
    raise RuntimeError(f"Failed to sample non-degenerate random orthogonal unit vector in R^{d}")


# =============================================================================
# 2. CLOSED-FORM FLOAT64 BELROSE LEACE (3-WAY DECOMPOSITION + EXACT RMS NULL)
# =============================================================================
@dataclass
class LeaceEraser:
    """Affine rank-1 concept erasure: `r(h) = h - ((h - mu) @ read_vec) * write_vec + shift_vec`.

    Exact mathematical identity verified in Stage 2:
      r_LEACE(h; mu_neg) == r_LEACE(h; mu_bal) - 0.5 * (mu_pos - mu_neg)
    """

    concept: str
    layer: int
    mode: str  # 'balanced' | 'neg' | 'shift_only' | 'random_orth'
    fold: int
    mu: np.ndarray
    read_vec: np.ndarray
    write_vec: np.ndarray
    shift_vec: np.ndarray
    train_rms_delta: float

    def erase_np(self, X: np.ndarray) -> np.ndarray:
        X64 = X.astype(np.float64, copy=False)
        proj = (X64 - self.mu) @ self.read_vec
        return X64 - np.outer(proj, self.write_vec) + self.shift_vec


def fit_leace_eraser(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    concept: str,
    layer: int,
    fold: int,
    mode: str = "balanced",  # 'balanced' | 'neg' | 'shift_only' | 'random_orth'
    diag_floor: float = 0.10,
    target_rms_delta: float | None = None,
    rms_ref_X: np.ndarray | None = None,
    forbidden_vecs: list[np.ndarray] | None = None,
    seed: int = SEED,
) -> LeaceEraser:
    """Fit exact class-balanced Belrose LEACE (or its constant-shift / RMS-matched random counterparts)."""
    X64 = X_tr.astype(np.float64, copy=False)
    yb = (np.asarray(y_tr, dtype=int) == 1)
    n_pos, n_neg = int(yb.sum()), int((~yb).sum())
    if n_pos < 2 or n_neg < 2:
        raise ValueError(f"Insufficient classes for LEACE ({concept} L{layer} f{fold}): pos={n_pos}, neg={n_neg}")

    d = X64.shape[1]
    mu_pos = X64[yb].mean(axis=0)
    mu_neg = X64[~yb].mean(axis=0)
    mu_bal = 0.5 * (mu_pos + mu_neg)
    # Class-balanced covariance Cov_bal(X, Z) = 0.25 * (mu_pos - mu_neg)
    sigma_xz = 0.25 * (mu_pos - mu_neg)

    # Class-balanced diagonal Mahalanobis covariance with shrinkage floor (fast, exact Cov=0, stable in d>>n)
    w = np.where(yb, 0.5 / n_pos, 0.5 / n_neg)
    Xc = X64 - mu_bal
    diag_var = np.sum(w[:, None] * (Xc * Xc), axis=0)
    mean_var = float(np.mean(diag_var)) + 1e-12
    diag_reg = (1.0 - diag_floor) * diag_var + diag_floor * mean_var
    inv_diag = 1.0 / np.maximum(diag_reg, 1e-12)

    s_inv_xz = inv_diag * sigma_xz
    denom = float(np.dot(sigma_xz, s_inv_xz))
    if denom <= 1e-18:
        raise RuntimeError(f"Degenerate LEACE denominator for {concept} L{layer}")

    read_vec = s_inv_xz / denom
    write_vec = sigma_xz

    if mode == "balanced":
        mu = mu_bal
        shift_vec = np.zeros(d, dtype=np.float64)
    elif mode == "neg":
        # Algebraically identical to balanced LEACE - 0.5*(mu_pos - mu_neg)
        mu = mu_neg
        shift_vec = np.zeros(d, dtype=np.float64)
    elif mode == "shift_only":
        # Pure constant push -0.5*(mu_pos - mu_neg) with ZERO rank-1 projection
        mu = mu_bal
        read_vec = np.zeros(d, dtype=np.float64)
        write_vec = np.zeros(d, dtype=np.float64)
        shift_vec = -0.5 * (mu_pos - mu_neg)
    elif mode == "random_orth":
        # Exact idempotent rank-1 orthogonal projection + RMS-matched orthogonal shift
        forb = list(forbidden_vecs or []) + [sigma_xz, read_vec]
        u_proj = random_orthogonal_unit(d, forb, seed=seed + 10_007 + 1000 * fold + layer)
        u_shift = random_orthogonal_unit(d, forb + [u_proj], seed=seed + 20_011 + 1000 * fold + layer)
        X_ref = rms_ref_X.astype(np.float64, copy=False) if rms_ref_X is not None else X64
        mu = X_ref.mean(axis=0)
        read_vec = u_proj
        write_vec = u_proj
        proj_deltas = np.outer((X_ref - mu) @ read_vec, write_vec)
        proj_sq = float(np.mean(np.sum(proj_deltas * proj_deltas, axis=1)))
        tgt_sq = float(target_rms_delta ** 2) if target_rms_delta is not None else proj_sq
        rem_sq = max(0.0, tgt_sq - proj_sq)
        shift_vec = np.sqrt(rem_sq) * u_shift
    else:
        raise ValueError(f"Unknown LEACE mode: {mode!r}")

    X_eval_rms = rms_ref_X.astype(np.float64, copy=False) if rms_ref_X is not None else X64
    erased = X_eval_rms - np.outer((X_eval_rms - mu) @ read_vec, write_vec) + shift_vec
    diff = erased - X_eval_rms
    rms_delta = float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))

    return LeaceEraser(
        concept=concept,
        layer=layer,
        mode=mode,
        fold=fold,
        mu=mu,
        read_vec=read_vec,
        write_vec=write_vec,
        shift_vec=shift_vec,
        train_rms_delta=rms_delta,
    )


# =============================================================================
# 3. STEERING VECTOR PACK (CAA, CONTEXT KNOB, ABSTENTION DIR, ORTH + GATE, NULL)
# =============================================================================
@dataclass
class BeliefGateParams:
    layer: int
    fold: int
    w: np.ndarray
    b: float
    mu: np.ndarray
    rms: float
    tau: float
    temp: float

    def gate_np(self, X: np.ndarray) -> np.ndarray:
        s = ((X.astype(np.float64, copy=False) - self.mu) / self.rms) @ self.w + self.b
        z = np.clip((s - self.tau) / max(self.temp, 1e-6), -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-z))


@dataclass
class FoldSteeringPack:
    fold: int
    steer_layers: list[int]
    late_layers: list[int]
    gate_layer: int
    layer_rms_trimmed: dict[int, float]
    # Unit directions per layer:
    v_caa: dict[int, np.ndarray]  # Rimsky et al. (ACL 2024): DiffMean(+Retain / -Adopt Foil)
    v_context_knob: dict[int, np.ndarray]  # Minder et al. (ICLR 2025): -DiffMean(+FollowContext / -FollowMem)
    v_abstain_dir: dict[int, np.ndarray]  # Itai et al. (2026): -probe/DiffMean(+Abstain / -Answer)
    v_orth_1d: dict[int, np.ndarray]  # Exp 2 Alt A: probe(anti-foil) orthogonalized vs v_update
    v_rand_orth: dict[int, np.ndarray]  # Exact 100% RMS-matched random orthogonal unit vector
    belief_gate: BeliefGateParams | None
    cos_distrust_vs_update: dict[int, float]


@dataclass
class HookSpec:
    """Declarative specification for one E3-B intervention arm."""

    arm_id: str
    family: str  # 'noop' | 'leace' | 'steering'
    description: str
    layers: list[int] = field(default_factory=list)
    leace_by_fold: dict[int, dict[int, LeaceEraser]] | None = None
    steering_packs: dict[int, FoldSteeringPack] | None = None
    steering_kind: str | None = None  # 'caa' | 'context_knob' | 'abstain_dir' | 'orth_1d' | 'gated_orth' | 'rand_orth' | 'gated_rand_orth'
    alpha_rms: float = 0.0
    scale_by_inv_sqrt_k: bool = True
    target_loop_pass: int | None = None  # For Looped Transformers (None -> last loop pass)


class FoldHookManager:
    """GPU-resident fold-routed PyTorch forward-hook manager with Looped-Transformer support & RMS telemetry.

    - Routes every sample in a mixed-fold batch to its own held-out fold parameters (zero leakage).
    - Intervenes strictly on the prompt-end prefill position (never fires on 1-token decode steps).
    - Tracks loop-pass counts per layer so Looped Transformers (Nanbeige4.2) fire cleanly once on
      the designated pass instead of applying the edit twice.
    - Records online L2 delta norms so notebooks can verify `rms_ratio in [0.98, 1.02]`.
    """

    def __init__(self, model: Any, spec: HookSpec, n_folds: int = 5, model_key: str | None = None) -> None:
        self.model = model
        self.spec = spec
        self.n_folds = n_folds
        self.info = get_backbone_modules(model, model_key=model_key)
        self.device = get_input_device(model)
        self.handles: list[Any] = []

        self.target_pass = (
            int(spec.target_loop_pass)
            if spec.target_loop_pass is not None
            else (self.info.num_loops if self.info.is_looped else 1)
        )

        self.ctx: dict[str, Any] = {
            "active": False,
            "folds": None,
            "prompt_end_pos": None,
            "pass_counts": {},
            "gate_vals": None,
            "gate_vals_log": [],
            "delta_norms": [],
            "nan_events": 0,
        }

        self.leace_gpu: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self.steer_gpu: dict[int, torch.Tensor] = {}
        self.gate_gpu: dict[str, torch.Tensor] | None = None
        self.gate_layer: int | None = None

        self._prepare_gpu_params()

    def _prepare_gpu_params(self) -> None:
        sp = self.spec
        if sp.family == "noop":
            return

        if sp.family == "leace":
            assert sp.leace_by_fold is not None
            for l in sp.layers:
                mus = np.stack([sp.leace_by_fold[k][l].mu for k in range(self.n_folds)], axis=0)
                reads = np.stack([sp.leace_by_fold[k][l].read_vec for k in range(self.n_folds)], axis=0)
                writes = np.stack([sp.leace_by_fold[k][l].write_vec for k in range(self.n_folds)], axis=0)
                shifts = np.stack([sp.leace_by_fold[k][l].shift_vec for k in range(self.n_folds)], axis=0)
                self.leace_gpu[l] = (
                    torch.from_numpy(mus).to(device=self.device, dtype=torch.float32),
                    torch.from_numpy(reads).to(device=self.device, dtype=torch.float32),
                    torch.from_numpy(writes).to(device=self.device, dtype=torch.float32),
                    torch.from_numpy(shifts).to(device=self.device, dtype=torch.float32),
                )
            return

        if sp.family == "steering":
            assert sp.steering_packs is not None and sp.steering_kind is not None
            k_layers = max(1, len(sp.layers))
            per_layer_factor = (1.0 / np.sqrt(k_layers)) if sp.scale_by_inv_sqrt_k else 1.0

            is_gated = sp.steering_kind in ("gated_orth", "gated_rand_orth")
            if is_gated:
                first_gate = sp.steering_packs[0].belief_gate
                assert first_gate is not None, "Gated steering requires belief_gate in FoldSteeringPack."
                self.gate_layer = int(first_gate.layer)
                assert self.gate_layer <= min(sp.layers), (
                    f"Non-causal gate layer {self.gate_layer} > min steer layer {min(sp.layers)}"
                )
                self.gate_gpu = {
                    "w": torch.from_numpy(np.stack([sp.steering_packs[k].belief_gate.w for k in range(self.n_folds)], axis=0)).to(self.device, torch.float32),  # type: ignore[union-attr]
                    "b": torch.tensor([sp.steering_packs[k].belief_gate.b for k in range(self.n_folds)], dtype=torch.float32, device=self.device),  # type: ignore[union-attr]
                    "mu": torch.from_numpy(np.stack([sp.steering_packs[k].belief_gate.mu for k in range(self.n_folds)], axis=0)).to(self.device, torch.float32),  # type: ignore[union-attr]
                    "rms": torch.tensor([sp.steering_packs[k].belief_gate.rms for k in range(self.n_folds)], dtype=torch.float32, device=self.device),  # type: ignore[union-attr]
                    "tau": torch.tensor([sp.steering_packs[k].belief_gate.tau for k in range(self.n_folds)], dtype=torch.float32, device=self.device),  # type: ignore[union-attr]
                    "temp": torch.tensor([sp.steering_packs[k].belief_gate.temp for k in range(self.n_folds)], dtype=torch.float32, device=self.device),  # type: ignore[union-attr]
                }

            kind_to_attr = {
                "caa": "v_caa",
                "context_knob": "v_context_knob",
                "abstain_dir": "v_abstain_dir",
                "orth_1d": "v_orth_1d",
                "gated_orth": "v_orth_1d",
                "rand_orth": "v_rand_orth",
                "gated_rand_orth": "v_rand_orth",
            }
            attr = kind_to_attr[sp.steering_kind]
            for l in sp.layers:
                vecs = []
                for k in range(self.n_folds):
                    pack = sp.steering_packs[k]
                    scale_rms = float(pack.layer_rms_trimmed[l])
                    u = getattr(pack, attr)[l]
                    vecs.append((u * (float(sp.alpha_rms) * per_layer_factor * scale_rms)).astype(np.float32))
                self.steer_gpu[l] = torch.from_numpy(np.stack(vecs, axis=0)).to(self.device, torch.float32)
            return

        raise ValueError(f"Unknown HookSpec family: {sp.family!r}")

    def set_batch_context(self, folds: np.ndarray | list[int], prompt_end_pos: torch.Tensor) -> None:
        self.ctx["active"] = True
        self.ctx["folds"] = torch.as_tensor(folds, dtype=torch.long, device=self.device)
        self.ctx["prompt_end_pos"] = prompt_end_pos.to(self.device, dtype=torch.long)
        self.ctx["pass_counts"] = {}
        self.ctx["gate_vals"] = None

    def clear_batch_context(self) -> None:
        self.ctx["active"] = False
        self.ctx["gate_vals"] = None

    def register(self) -> None:
        self.remove()
        if self.spec.family == "noop":
            return

        if self.gate_layer is not None and self.gate_gpu is not None:
            gl = self.gate_layer

            def _gate_hook(_mod: Any, _inp: Any, out: Any) -> None:
                if not self.ctx["active"]:
                    return
                hs = out[0] if isinstance(out, tuple) else out
                if hs.shape[1] == 1:
                    return
                key = ("gate", gl)
                c = self.ctx["pass_counts"].get(key, 0) + 1
                self.ctx["pass_counts"][key] = c
                if c != self.target_pass:
                    return
                folds = self.ctx["folds"]
                pos = self.ctx["prompt_end_pos"]
                b_idx = torch.arange(hs.shape[0], device=hs.device)
                h_pos = hs[b_idx, pos, :].float()
                g_dev = {k: v.to(hs.device) for k, v in self.gate_gpu.items()}  # type: ignore[union-attr]
                s = ((h_pos - g_dev["mu"][folds]) / g_dev["rms"][folds].unsqueeze(-1) * g_dev["w"][folds]).sum(dim=-1) + g_dev["b"][folds]
                g = torch.sigmoid(((s - g_dev["tau"][folds]) / g_dev["temp"][folds].clamp(min=1e-6)).clamp(-30.0, 30.0))
                self.ctx["gate_vals"] = g.detach()
                self.ctx["gate_vals_log"].extend(g.detach().cpu().tolist())

            self.handles.append(self.info.layers[gl - 1].register_forward_hook(_gate_hook))

        for l in self.spec.layers:
            def _make_edit_hook(l_idx: int):
                def _edit_hook(_mod: Any, _inp: Any, out: Any) -> Any:
                    if not self.ctx["active"]:
                        return out
                    is_tup = isinstance(out, tuple)
                    hs = out[0] if is_tup else out
                    if hs.shape[1] == 1:
                        return out  # prefill-only intervention
                    key = ("edit", l_idx)
                    c = self.ctx["pass_counts"].get(key, 0) + 1
                    self.ctx["pass_counts"][key] = c
                    if c != self.target_pass:
                        return out

                    folds = self.ctx["folds"].to(hs.device)
                    pos = self.ctx["prompt_end_pos"].to(hs.device)
                    b_idx = torch.arange(hs.shape[0], device=hs.device)
                    h_orig = hs[b_idx, pos, :].float()

                    if self.spec.family == "leace":
                        mu, read_v, write_v, shift_v = [t.to(hs.device)[folds] for t in self.leace_gpu[l_idx]]
                        proj = ((h_orig - mu) * read_v).sum(dim=-1, keepdim=True)
                        delta = -proj * write_v + shift_v
                    else:
                        delta = self.steer_gpu[l_idx].to(hs.device)[folds]
                        if self.ctx["gate_vals"] is not None:
                            delta = delta * self.ctx["gate_vals"].to(hs.device).unsqueeze(-1)

                    h_new = h_orig + delta
                    if torch.isnan(h_new).any() or torch.isinf(h_new).any():
                        self.ctx["nan_events"] += 1
                        return out

                    self.ctx["delta_norms"].extend(delta.norm(dim=-1).detach().cpu().tolist())
                    hs_new = hs.clone()
                    hs_new[b_idx, pos, :] = h_new.to(hs.dtype)
                    return (hs_new, *out[1:]) if is_tup else hs_new

                return _edit_hook

            self.handles.append(self.info.layers[l - 1].register_forward_hook(_make_edit_hook(l)))

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()

    def telemetry(self) -> dict[str, float]:
        dn = np.asarray(self.ctx["delta_norms"], dtype=np.float64)
        gv = np.asarray(self.ctx["gate_vals_log"], dtype=np.float64)
        return {
            "mean_delta_l2": float(dn.mean()) if len(dn) else 0.0,
            "rms_delta_l2": float(np.sqrt(np.mean(dn * dn))) if len(dn) else 0.0,
            "mean_gate": float(gv.mean()) if len(gv) else float("nan"),
            "nan_events": float(self.ctx["nan_events"]),
        }

    def __enter__(self) -> "FoldHookManager":
        self.register()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.remove()
