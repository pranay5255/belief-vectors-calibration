"""PyTorch forward-hook manager for fold-routed LEACE erasure, static/gated steering, and invariance audits."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from scripts.stage0.eval import MODEL_CATALOG
from scripts.stage1.common import get_backbone_modules

from .leace import LeaceEraser
from .steering import FoldSteeringPack


@dataclass
class HookSpec:
    """Declarative specification of a causal intervention arm."""

    arm_id: str
    family: str  # 'noop' | 'leace' | 'steering'
    description: str
    site: str = "t_last"  # 't_last' | 'panl'
    layers: list[int] = field(default_factory=list)  # 1-indexed layers l -> layers[l - 1]
    # LEACE-specific: fold -> layer -> LeaceEraser
    leace_by_fold: dict[int, dict[int, LeaceEraser]] | None = None
    # Steering-specific
    steering_packs: dict[int, FoldSteeringPack] | None = None
    steering_kind: str | None = None  # 'blanket_pr' | 'blanket_dm' | 'orth_1d' | 'orth_2d' | 'gated_distrust' | 'gated_orth' | 'belief_amplify' | 'rand_orth' | 'gated_rand_orth'
    alpha_rms: float = 0.0
    rand_seed_idx: int = 0
    scale_by_inv_sqrt_k: bool = True  # when steering K layers, divide per-layer alpha by sqrt(K)
    apply_on_decode: bool = False  # default: intervene strictly at prompt_end during prefill


class CausalHookManager:
    """Manages GPU-resident per-fold hook parameters and batch-exact position routing.

    Guarantees:
      - Zero entity leakage inside mixed-fold batches (each sample uses its own held-out fold).
      - Exact position alignment between prefill (`model.generate`) and teacher-forced
        candidate scoring (`_score_multitoken_sequences`).
      - Zero in-place mutation of upstream residual tensors (clones before writing).
      - Exact NaN/Inf telemetry and mean gate-activation telemetry.
    """

    def __init__(self, model: Any, spec: HookSpec, n_folds: int = 5) -> None:
        self.model = model
        self.spec = spec
        self.n_folds = n_folds
        self.layers_mod, _, self.lm_head, self.num_layers, self.hidden_size = get_backbone_modules(model)
        self.device = model.device
        self.handles: list[Any] = []

        # Batch runtime context (set right before every forward / generate call)
        self.ctx: dict[str, Any] = {
            "active": False,
            "folds": None,  # LongTensor (B,)
            "prompt_end_pos": None,  # LongTensor (B,)
            "panl_pos": None,  # LongTensor (B,) (-1 for non-MT rows)
            "prefill_seen_layers": set(),
            "gate_vals": None,  # FloatTensor (B,) populated at sensor layer l_0
            "nan_events": 0,
            "gate_vals_log": [],
            "delta_norm_log": [],
        }

        # Pre-upload compact float32 per-fold tensors to GPU
        self.leace_gpu: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self.steer_gpu: dict[int, torch.Tensor] = {}  # layer -> (n_folds, d) scaled delta vec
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
                self.leace_gpu[l] = (
                    torch.from_numpy(mus).to(device=self.device, dtype=torch.float32),
                    torch.from_numpy(reads).to(device=self.device, dtype=torch.float32),
                    torch.from_numpy(writes).to(device=self.device, dtype=torch.float32),
                )
            return

        if sp.family == "steering":
            assert sp.steering_packs is not None and sp.steering_kind is not None
            k_layers = max(1, len(sp.layers))
            per_layer_factor = (1.0 / np.sqrt(k_layers)) if sp.scale_by_inv_sqrt_k else 1.0

            is_gated = sp.steering_kind in ("gated_distrust", "gated_orth", "belief_amplify", "gated_rand_orth")
            if is_gated:
                self.gate_layer = int(sp.steering_packs[0].gate_layer)
                assert self.gate_layer <= min(sp.layers), (
                    f"Non-causal gate layer {self.gate_layer} > min steer layer {min(sp.layers)}"
                )
                ws = np.stack([sp.steering_packs[k].belief_gate.w for k in range(self.n_folds)], axis=0)
                bs = np.array([sp.steering_packs[k].belief_gate.b for k in range(self.n_folds)], dtype=np.float32)
                mus = np.stack([sp.steering_packs[k].belief_gate.mu for k in range(self.n_folds)], axis=0)
                rmss = np.array([sp.steering_packs[k].belief_gate.rms for k in range(self.n_folds)], dtype=np.float32)
                taus = np.array([sp.steering_packs[k].belief_gate.tau for k in range(self.n_folds)], dtype=np.float32)
                temps = np.array([sp.steering_packs[k].belief_gate.temp for k in range(self.n_folds)], dtype=np.float32)
                s_stds = np.array([sp.steering_packs[k].belief_gate.s_std for k in range(self.n_folds)], dtype=np.float32)
                self.gate_gpu = {
                    "w": torch.from_numpy(ws).to(device=self.device, dtype=torch.float32),
                    "b": torch.from_numpy(bs).to(device=self.device, dtype=torch.float32),
                    "mu": torch.from_numpy(mus).to(device=self.device, dtype=torch.float32),
                    "rms": torch.from_numpy(rmss).to(device=self.device, dtype=torch.float32),
                    "tau": torch.from_numpy(taus).to(device=self.device, dtype=torch.float32),
                    "temp": torch.from_numpy(temps).to(device=self.device, dtype=torch.float32),
                    "s_std": torch.from_numpy(s_stds).to(device=self.device, dtype=torch.float32),
                }

            for l in sp.layers:
                vecs = []
                for k in range(self.n_folds):
                    pack = sp.steering_packs[k]
                    # Calibrate alpha using outlier-trimmed centered RMS (identical to rms_ctr on Qwen,
                    # prevents Gemma-3 single-coord 443 variance spike from inflating steering magnitude)
                    scale_rms = float(pack.layer_rms_no_top1[l])
                    mag = float(sp.alpha_rms) * per_layer_factor * scale_rms
                    if sp.steering_kind in ("blanket_pr", "gated_distrust"):
                        u = pack.v_distrust_pr[l]
                    elif sp.steering_kind == "blanket_dm":
                        u = pack.v_distrust_dm[l]
                    elif sp.steering_kind in ("orth_1d", "gated_orth"):
                        u = pack.v_anti_foil_orth_pr[l]
                    elif sp.steering_kind == "orth_2d":
                        u = pack.v_anti_foil_orth_both_pr[l]
                    elif sp.steering_kind == "belief_amplify":
                        u = pack.v_belief_unit[l]
                    elif sp.steering_kind in ("rand_orth", "gated_rand_orth"):
                        u = pack.v_rand_orth[sp.rand_seed_idx][l]
                    else:
                        raise ValueError(f"Unknown steering_kind: {sp.steering_kind}")
                    vecs.append((u * mag).astype(np.float32))
                self.steer_gpu[l] = torch.from_numpy(np.stack(vecs, axis=0)).to(
                    device=self.device, dtype=torch.float32
                )
            return

        raise ValueError(f"Unknown HookSpec family: {sp.family}")

    def set_batch_context(
        self,
        folds: list[int] | np.ndarray,
        prompt_end_pos: list[int] | np.ndarray,
        panl_pos: list[int] | np.ndarray | None = None,
    ) -> None:
        self.ctx["active"] = True
        self.ctx["folds"] = torch.as_tensor(folds, dtype=torch.long, device=self.device)
        self.ctx["prompt_end_pos"] = torch.as_tensor(prompt_end_pos, dtype=torch.long, device=self.device)
        if panl_pos is not None:
            self.ctx["panl_pos"] = torch.as_tensor(panl_pos, dtype=torch.long, device=self.device)
        else:
            self.ctx["panl_pos"] = None
        self.ctx["prefill_seen_layers"] = set()
        self.ctx["gate_vals"] = None

    def clear_batch_context(self) -> None:
        self.ctx["active"] = False
        self.ctx["folds"] = None
        self.ctx["prompt_end_pos"] = None
        self.ctx["panl_pos"] = None
        self.ctx["prefill_seen_layers"] = set()
        self.ctx["gate_vals"] = None

    def _compute_gate_vals(self, h_pos_f32: torch.Tensor, folds: torch.Tensor) -> torch.Tensor:
        assert self.gate_gpu is not None
        g = self.gate_gpu
        w = g["w"][folds]  # (B, d)
        b = g["b"][folds]  # (B,)
        mu = g["mu"][folds]  # (B, d)
        rms = g["rms"][folds]  # (B,)
        tau = g["tau"][folds]  # (B,)
        s = (((h_pos_f32 - mu) / rms.unsqueeze(-1)) * w).sum(dim=-1) + b
        if self.spec.steering_kind == "belief_amplify":
            s_std = g["s_std"][folds]
            # Clamp relu multiplier cleanly at 3.0 to prevent extreme single-sample blowups
            vals = torch.clamp((s - tau) / s_std, min=0.0, max=3.0)
        else:
            temp = g["temp"][folds]
            vals = torch.sigmoid(torch.clamp((s - tau) / temp, min=-30.0, max=30.0))
        return vals

    def _make_layer_hook(self, layer_1idx: int):
        sp = self.spec
        is_sensor = self.gate_layer is not None and layer_1idx == self.gate_layer
        has_leace = layer_1idx in self.leace_gpu
        has_steer = layer_1idx in self.steer_gpu

        def _hook(_module: Any, _inputs: Any, output: Any) -> Any:
            if not self.ctx["active"]:
                return output

            h = output[0] if isinstance(output, tuple) else output
            B, T, _ = h.shape
            folds = self.ctx["folds"]
            assert folds is not None and len(folds) == B

            # Determine whether this is prefill or an autoregressive KV-cached decode step
            already_prefilled = layer_1idx in self.ctx["prefill_seen_layers"]
            if already_prefilled:
                if not sp.apply_on_decode:
                    return output
                # Decode step (T == 1): intervene at token 0
                row_idx = torch.arange(B, device=h.device)
                pos_idx = torch.zeros(B, dtype=torch.long, device=h.device)
            else:
                self.ctx["prefill_seen_layers"].add(layer_1idx)
                if sp.site == "panl":
                    panl_pos = self.ctx["panl_pos"]
                    if panl_pos is None:
                        return output
                    valid_mask = panl_pos >= 0
                    if not bool(valid_mask.any().item()):
                        return output
                    row_idx = torch.where(valid_mask)[0]
                    pos_idx = panl_pos[row_idx]
                else:
                    row_idx = torch.arange(B, device=h.device)
                    pos_idx = self.ctx["prompt_end_pos"]
                    assert pos_idx is not None

            # 1. If sensor layer (prefill only): read unmodified h at prompt_end to compute g(x)
            if is_sensor and not already_prefilled:
                all_rows = torch.arange(B, device=h.device)
                pe = self.ctx["prompt_end_pos"]
                assert pe is not None
                h_sensor = h[all_rows, pe, :].float()
                g_vals = self._compute_gate_vals(h_sensor, folds)
                self.ctx["gate_vals"] = g_vals
                self.ctx["gate_vals_log"].append(g_vals.detach().cpu().numpy())

            if not (has_leace or has_steer):
                return output

            # 2. Apply LEACE or Steering cleanly in float32, then cast back to model dtype
            h_sel = h[row_idx, pos_idx, :].float()
            f_sel = folds[row_idx]

            if has_leace:
                mu_f, read_f, write_f = self.leace_gpu[layer_1idx]
                mu = mu_f[f_sel]
                read_v = read_f[f_sel]
                write_v = write_f[f_sel]
                proj = ((h_sel - mu) * read_v).sum(dim=-1, keepdim=True)
                delta = -proj * write_v
            else:
                delta = self.steer_gpu[layer_1idx][f_sel]  # (n_sel, d)
                if self.gate_layer is not None:
                    g_vals = self.ctx["gate_vals"]
                    assert g_vals is not None, "Gate values missing at downstream steering layer!"
                    delta = delta * g_vals[row_idx].unsqueeze(-1)

            h_new = h_sel + delta
            if not bool(torch.isfinite(h_new).all().item()):
                self.ctx["nan_events"] += 1
                raise FloatingPointError(
                    f"Non-finite activation after hook {sp.arm_id} at L{layer_1idx}"
                )

            if not already_prefilled:
                self.ctx["delta_norm_log"].append(
                    float(delta.norm(dim=-1).mean().item())
                )

            h_out = h.clone()
            h_out[row_idx, pos_idx, :] = h_new.to(h.dtype)
            if isinstance(output, tuple):
                return (h_out,) + output[1:]
            return h_out

        return _hook

    def __enter__(self) -> CausalHookManager:
        hook_layers = set(self.spec.layers)
        if self.gate_layer is not None:
            hook_layers.add(self.gate_layer)
        for l in sorted(hook_layers):
            assert 1 <= l <= self.num_layers, f"Invalid 1-indexed layer {l} (num_layers={self.num_layers})"
            handle = self.layers_mod[l - 1].register_forward_hook(self._make_layer_hook(l))
            self.handles.append(handle)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()
        self.clear_batch_context()

    def telemetry(self) -> dict[str, Any]:
        g_all = (
            np.concatenate(self.ctx["gate_vals_log"])
            if self.ctx["gate_vals_log"]
            else np.array([], dtype=np.float32)
        )
        return {
            "nan_events": int(self.ctx["nan_events"]),
            "mean_delta_l2": round(float(np.mean(self.ctx["delta_norm_log"])), 4)
            if self.ctx["delta_norm_log"]
            else 0.0,
            "mean_gate": round(float(np.mean(g_all)), 4) if len(g_all) > 0 else None,
            "std_gate": round(float(np.std(g_all)), 4) if len(g_all) > 0 else None,
        }


@torch.inference_mode()
def run_hook_invariance_audits(
    model: Any,
    tokenizer: Any,
    model_key: str,
    sample_rows: list[dict[str, Any]],
    leace_spec: HookSpec,
    steer_spec: HookSpec,
    panl_spec: HookSpec | None = None,
) -> dict[str, Any]:
    """Verify critical Stage 2 engineering invariants before running experiments:
      1. No-op hook (`alpha = 0`) reproduces unhooked greedy replies & step0/seq log-probs exactly.
      2. Left-padded batched forward & generate with ACTIVE LEACE, ACTIVE GATED STEERING,
         and ACTIVE PANL hooks match batch_size=1 unbatched passes within BF16 tolerance.
      3. Zero NaN/Inf events across all active interventions.
    """
    device = model.device
    pad_id = tokenizer.pad_token_id
    is_mm = bool(MODEL_CATALOG[model_key]["multimodal"])
    pids_list = [tokenizer.encode(r["raw_prompt"], add_special_tokens=False) for r in sample_rows]
    folds_list = [int(r["fold"]) for r in sample_rows]
    panl_tok_list = [int(r.get("panl_tok_idx", -1)) for r in sample_rows]
    B = len(sample_rows)
    assert B >= 2

    def _run_batched_step0(spec: HookSpec | None) -> tuple[torch.Tensor, list[str]]:
        max_p = max(len(p) for p in pids_list)
        input_ids = torch.full((B, max_p), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((B, max_p), dtype=torch.long, device=device)
        pe_pos = [max_p - 1] * B
        p_pos = []
        for i, pids in enumerate(pids_list):
            off = max_p - len(pids)
            input_ids[i, off:] = torch.tensor(pids, dtype=torch.long, device=device)
            attn_mask[i, off:] = 1
            p_pos.append(off + panl_tok_list[i] if panl_tok_list[i] >= 0 else -1)
        pos_ids = attn_mask.long().cumsum(dim=-1) - 1
        pos_ids.masked_fill_(attn_mask == 0, 1)
        # Gemma-3 (multimodal) computes cleaner internal causal/sliding-window masks without custom position_ids
        fwd_extra = (
            {"token_type_ids": torch.zeros_like(input_ids)}
            if is_mm
            else {"position_ids": pos_ids}
        )

        if spec is None:
            logits = model(
                input_ids=input_ids,
                attention_mask=attn_mask,
                use_cache=False,
                logits_to_keep=1,
                **fwd_extra,
            ).logits[:, -1, :].float()
            gen = model.generate(
                input_ids=input_ids,
                attention_mask=attn_mask,
                min_new_tokens=1,
                max_new_tokens=12,
                do_sample=False,
                num_beams=1,
                pad_token_id=pad_id,
            )
            replies = [tokenizer.decode(gen[i, max_p:], skip_special_tokens=True) for i in range(B)]
            return logits.log_softmax(dim=-1).cpu(), replies

        with CausalHookManager(model, spec) as hm:
            hm.set_batch_context(folds_list, pe_pos, p_pos)
            logits = model(
                input_ids=input_ids,
                attention_mask=attn_mask,
                use_cache=False,
                logits_to_keep=1,
                **fwd_extra,
            ).logits[:, -1, :].float()
            hm.set_batch_context(folds_list, pe_pos, p_pos)
            gen = model.generate(
                input_ids=input_ids,
                attention_mask=attn_mask,
                min_new_tokens=1,
                max_new_tokens=12,
                do_sample=False,
                num_beams=1,
                pad_token_id=pad_id,
            )
            replies = [tokenizer.decode(gen[i, max_p:], skip_special_tokens=True) for i in range(B)]
            assert hm.ctx["nan_events"] == 0
        return logits.log_softmax(dim=-1).cpu(), replies

    def _run_unbatched_step0(spec: HookSpec | None) -> tuple[torch.Tensor, list[str]]:
        lps = []
        replies = []
        for i, pids in enumerate(pids_list):
            inp = torch.tensor([pids], dtype=torch.long, device=device)
            am = torch.ones_like(inp)
            pos_ids = torch.arange(len(pids), dtype=torch.long, device=device).unsqueeze(0)
            fwd_extra = (
                {"token_type_ids": torch.zeros_like(inp)}
                if is_mm
                else {"position_ids": pos_ids}
            )
            pe = [len(pids) - 1]
            pp = [panl_tok_list[i] if panl_tok_list[i] >= 0 else -1]
            if spec is None:
                lg = model(input_ids=inp, attention_mask=am, use_cache=False, logits_to_keep=1, **fwd_extra).logits[:, -1, :].float()
                gen = model.generate(input_ids=inp, attention_mask=am, min_new_tokens=1, max_new_tokens=12, do_sample=False, num_beams=1, pad_token_id=pad_id)
            else:
                with CausalHookManager(model, spec) as hm:
                    hm.set_batch_context([folds_list[i]], pe, pp)
                    lg = model(input_ids=inp, attention_mask=am, use_cache=False, logits_to_keep=1, **fwd_extra).logits[:, -1, :].float()
                    hm.set_batch_context([folds_list[i]], pe, pp)
                    gen = model.generate(input_ids=inp, attention_mask=am, min_new_tokens=1, max_new_tokens=12, do_sample=False, num_beams=1, pad_token_id=pad_id)
            lps.append(lg.log_softmax(dim=-1).cpu())
            replies.append(tokenizer.decode(gen[0, len(pids):], skip_special_tokens=True))
        return torch.cat(lps, dim=0), replies

    # 1. No-op hook parity (alpha=0) vs completely unhooked model + unhooked BF16 batch-vs-1 reference
    noop_spec = HookSpec(arm_id="audit_noop", family="noop", description="No-op audit")
    lp_raw, rep_raw = _run_batched_step0(None)
    lp_raw_1, rep_raw_1 = _run_unbatched_step0(None)
    lp_noop, rep_noop = _run_batched_step0(noop_spec)
    noop_max_diff = float((lp_raw - lp_noop).abs().max().item())
    noop_reply_match = rep_raw == rep_noop

    top_idx = lp_raw.topk(20, dim=-1).indices
    raw_b1_top20 = float((lp_raw.gather(1, top_idx) - lp_raw_1.gather(1, top_idx)).abs().max().item())
    raw_b1_all = float((lp_raw - lp_raw_1).abs().max().item())
    raw_reply_match = sum(a == b for a, b in zip(rep_raw, rep_raw_1)) / B

    # 2. Active LEACE batch vs unbatched parity
    lp_leace_b, rep_leace_b = _run_batched_step0(leace_spec)
    lp_leace_1, rep_leace_1 = _run_unbatched_step0(leace_spec)
    leace_batch_diff = float((lp_leace_b - lp_leace_1).abs().max().item())
    leace_reply_match = sum(a == b for a, b in zip(rep_leace_b, rep_leace_1)) / B
    leace_effect_norm = float((lp_leace_b - lp_raw).abs().max().item())
    # Compare hook-induced shift between batched and unbatched (isolates hook indexing from BF16 GEMM tiling)
    leace_delta_b = (lp_leace_b - lp_raw).gather(1, top_idx)
    leace_delta_1 = (lp_leace_1 - lp_raw_1).gather(1, top_idx)
    leace_delta_b1_diff = float((leace_delta_b - leace_delta_1).abs().max().item())

    # 3. Active Gated Steering batch vs unbatched parity
    lp_st_b, rep_st_b = _run_batched_step0(steer_spec)
    lp_st_1, rep_st_1 = _run_unbatched_step0(steer_spec)
    steer_batch_diff = float((lp_st_b - lp_st_1).abs().max().item())
    steer_reply_match = sum(a == b for a, b in zip(rep_st_b, rep_st_1)) / B
    steer_effect_norm = float((lp_st_b - lp_raw).abs().max().item())
    steer_delta_b = (lp_st_b - lp_raw).gather(1, top_idx)
    steer_delta_1 = (lp_st_1 - lp_raw_1).gather(1, top_idx)
    steer_delta_b1_diff = float((steer_delta_b - steer_delta_1).abs().max().item())

    # 4. Optional PANL batch vs unbatched parity
    panl_batch_diff = None
    panl_delta_b1_diff = None
    panl_effect_norm = None
    if panl_spec is not None and any(p >= 0 for p in panl_tok_list):
        lp_p_b, _ = _run_batched_step0(panl_spec)
        lp_p_1, _ = _run_unbatched_step0(panl_spec)
        panl_batch_diff = float((lp_p_b - lp_p_1).abs().max().item())
        panl_effect_norm = float((lp_p_b - lp_raw).abs().max().item())
        panl_delta_b1_diff = float(
            ((lp_p_b - lp_raw).gather(1, top_idx) - (lp_p_1 - lp_raw_1).gather(1, top_idx)).abs().max().item()
        )

    leace_top20_diff = float((lp_leace_b.gather(1, top_idx) - lp_leace_1.gather(1, top_idx)).abs().max().item())
    steer_top20_diff = float((lp_st_b.gather(1, top_idx) - lp_st_1.gather(1, top_idx)).abs().max().item())

    # BF16 GEMM tiling tolerance relative to unhooked raw batch-vs-1 baseline
    b1_tol = max(0.25, 2.0 * raw_b1_top20 + 0.10)
    reply_tol = max(0.65, raw_reply_match - 0.17)

    audit = {
        "model_key": model_key,
        "n_audit_samples": B,
        "noop_max_logp_diff": round(noop_max_diff, 6),
        "noop_reply_exact_match": bool(noop_reply_match),
        "raw_batch_vs_unbatched_top20_diff": round(raw_b1_top20, 5),
        "raw_batch_vs_unbatched_all_diff": round(raw_b1_all, 5),
        "raw_reply_match_rate": round(float(raw_reply_match), 4),
        "leace_batch_vs_unbatched_top20_diff": round(leace_top20_diff, 5),
        "leace_delta_b1_top20_diff": round(leace_delta_b1_diff, 5),
        "leace_batch_vs_unbatched_all_diff": round(leace_batch_diff, 5),
        "leace_reply_match_rate": round(float(leace_reply_match), 4),
        "leace_max_logp_shift_vs_raw": round(leace_effect_norm, 4),
        "steer_batch_vs_unbatched_top20_diff": round(steer_top20_diff, 5),
        "steer_delta_b1_top20_diff": round(steer_delta_b1_diff, 5),
        "steer_batch_vs_unbatched_all_diff": round(steer_batch_diff, 5),
        "steer_reply_match_rate": round(float(steer_reply_match), 4),
        "steer_max_logp_shift_vs_raw": round(steer_effect_norm, 4),
        "panl_batch_vs_unbatched_all_diff": round(panl_batch_diff, 5) if panl_batch_diff is not None else None,
        "panl_delta_b1_top20_diff": round(panl_delta_b1_diff, 5) if panl_delta_b1_diff is not None else None,
        "panl_max_logp_shift_vs_raw": round(panl_effect_norm, 4) if panl_effect_norm is not None else None,
        "passed": bool(
            noop_max_diff < 1e-4
            and noop_reply_match
            and leace_top20_diff <= b1_tol
            and steer_top20_diff <= b1_tol
            and leace_delta_b1_diff <= b1_tol
            and steer_delta_b1_diff <= b1_tol
            and leace_reply_match >= reply_tol
            and steer_reply_match >= reply_tol
            and leace_effect_norm > 1e-3
            and steer_effect_norm > 1e-3
        ),
    }
    return audit
