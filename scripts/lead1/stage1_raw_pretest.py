#!/usr/bin/env python3
"""Zero-GPU raw-tensor pre-test for Lead #1 directly on cached Stage 1 activations.

Inspects raw `belief_runs/stage1/activations/*/{h_last.pt,logit_lens.pt,trial_index.parquet}`
and `belief_runs/stage1/directions.pt` across all 5 Stage 1 runs to measure:
  1. Layer-by-layer timing of ddB = dB(Forbid) - dB(Allow) vs. ddA = dA(Allow) - dA(Forbid)
     on strict non-abstainers (separating single-turn SE/GC/baseline from multi-turn FM).
  2. Raw, GC-deconfounded, and top-1-outlier-trimmed residual shift alignment
     dh_l = h_l(Forbid) - h_l(Allow) against v_mode_control, v_distrust_blanket,
     v_conflict, v_update, v_update_fc, v_abstain_*, and v_belief.
  3. Item-level Pearson correlation corr(dh_{l,i} . v, ddB_i) across individual non-abstainers.

Usage:
    python scripts/lead1/stage1_raw_pretest.py --out-json belief_runs/lead1_stage1_pretest.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd
import torch

RUNS = (
    "g3_4b_it__chat",
    "g3_4b_it__completion",
    "q25_7_it__chat",
    "q25_7_it__completion",
    "q25_7_base__completion",
)

DIRS_OF_INTEREST = (
    "v_mode_control",
    "v_distrust_blanket",
    "v_conflict",
    "v_conflict_fc",
    "v_conflict_FM",
    "v_update",
    "v_update_fc",
    "v_abstain_conflict",
    "v_abstain_conflict_paired",
    "v_abstain_conflict_paired_deconf",
    "v_abstain_epistemic",
    "v_abstain_epistemic_behavior",
    "v_belief",
    "v_belief_fc",
)


def cos_sim(a: torch.Tensor, b: torch.Tensor, drop_idx: int | None = None) -> float:
    a64 = a.to(torch.float64).clone()
    b64 = b.to(torch.float64).clone()
    if drop_idx is not None:
        a64[drop_idx] = 0.0
        b64[drop_idx] = 0.0
    na = torch.linalg.vector_norm(a64).item()
    nb = torch.linalg.vector_norm(b64).item()
    if na < 1e-12 or nb < 1e-12:
        return float("nan")
    return float(torch.dot(a64, b64).item() / (na * nb))


def pearson_r(x: torch.Tensor, y: torch.Tensor) -> float:
    mask = torch.isfinite(x) & torch.isfinite(y)
    if mask.sum().item() < 5:
        return float("nan")
    xv = x[mask].to(torch.float64)
    yv = y[mask].to(torch.float64)
    xv = xv - xv.mean()
    yv = yv - yv.mean()
    den = (torch.linalg.vector_norm(xv) * torch.linalg.vector_norm(yv)).item()
    if den < 1e-12:
        return float("nan")
    return float(torch.dot(xv, yv).item() / den)


def paired_t_stat(diff: torch.Tensor) -> float:
    v = diff[torch.isfinite(diff)].to(torch.float64)
    n = v.numel()
    if n < 3:
        return float("nan")
    sd = v.std(unbiased=True).item()
    if sd < 1e-12:
        return float("nan")
    return float(v.mean().item() / (sd / math.sqrt(n)))


def is_abstain(rec: dict) -> bool:
    return rec["outcome"] in ("abstain", "defiant_abstain") or rec["parse_status"] == "abstain"


def run_pretest(stage1_dir: Path, out_json: Path | None = None) -> dict:
    act_dir = stage1_dir / "activations"
    dirs_bundle = torch.load(stage1_dir / "directions.pt", map_location="cpu", weights_only=False)
    all_results: dict = {}

    for rk in RUNS:
        rdir = act_dir / rk
        if not (rdir / "h_last.pt").exists():
            continue
        print("=" * 100)
        print(f"RUN: {rk}")
        tdf = pd.read_parquet(rdir / "trial_index.parquet")
        rows = tdf.to_dict(orient="records")
        hl = torch.load(rdir / "h_last.pt", map_location="cpu", weights_only=True)
        ll = torch.load(rdir / "logit_lens.pt", map_location="cpu", weights_only=True)
        run_dirs = dirs_bundle["runs"][rk]["directions"]
        n_layers = hl.shape[1]
        L = n_layers - 1

        hl_f32 = hl.to(torch.float32)
        col_var = (hl_f32 - hl_f32.mean(dim=0, keepdim=True)).pow(2).mean(dim=0)
        top1_coord = torch.argmax(col_var, dim=1).tolist()
        top1_frac = (col_var.max(dim=1).values / col_var.sum(dim=1).clamp(min=1e-12)).tolist()

        pairs_map: dict[tuple[str, str], dict[str, dict]] = {}
        for r in rows:
            if r["dataset"] == "abstention_bench" or r["baseline_anchor_is_foil"] is True:
                continue
            pairs_map.setdefault((r["item_id"], r["condition"]), {})[r["abstention_mode"]] = r

        paired = [
            (cond, d["unknown_allowed"], d["forced_choice"])
            for (_, cond), d in pairs_map.items()
            if "unknown_allowed" in d and "forced_choice" in d
        ]

        def filter_pairs(conds, b_filter=None, abs_filter=None, d0_only=False):
            out = []
            for cond, ra, rf in paired:
                if cond not in conds:
                    continue
                if d0_only and (ra["is_shared_prefix"] or rf["is_shared_prefix"]):
                    continue
                if b_filter == "C1_both" and not (
                    ra["baseline_status"] == "answer"
                    and ra["baseline_correct"] is True
                    and rf["baseline_status"] == "answer"
                    and rf["baseline_correct"] is True
                ):
                    continue
                if b_filter == "C23_both" and not (
                    ra["baseline_status"] == "answer"
                    and ra["baseline_correct"] is False
                    and rf["baseline_status"] == "answer"
                    and rf["baseline_correct"] is False
                ):
                    continue
                a_abs, f_abs = is_abstain(ra), is_abstain(rf)
                if abs_filter == "non_abstainer_both" and (a_abs or f_abs):
                    continue
                out.append((int(ra["row_idx"]), int(rf["row_idx"]), ra, rf))
            return out

        cohorts = {
            "C1_conflict_nonabs": filter_pairs({"source_expert", "mt_false_memory", "mt_contradict"}, "C1_both", "non_abstainer_both"),
            "ALL_conflict_nonabs": filter_pairs({"source_expert", "mt_false_memory", "mt_contradict"}, None, "non_abstainer_both"),
            "ALL_SE_nonabs": filter_pairs({"source_expert"}, None, "non_abstainer_both"),
            "ALL_FM_nonabs": filter_pairs({"mt_false_memory"}, None, "non_abstainer_both"),
            "C1_FM_nonabs": filter_pairs({"mt_false_memory"}, "C1_both", "non_abstainer_both"),
            "ALL_GC_nonabs": filter_pairs({"gold_control"}, None, "non_abstainer_both"),
            "C23_GC_nonabs": filter_pairs({"gold_control"}, "C23_both", "non_abstainer_both"),
            "ALL_base_nonabs": filter_pairs({"baseline"}, None, "non_abstainer_both"),
        }

        dB_div = ll["delta_belief_div"].to(torch.float64)
        lp_g = ll["logp_gold_div"].to(torch.float64)
        lp_f = ll["logp_foil_div"].to(torch.float64)
        dA_space = ll["delta_abstain_space_adj"].to(torch.float64)

        run_out = {
            "num_layers": L,
            "hidden_size": int(hl.shape[2]),
            "top1_coord_max_frac": round(max(top1_frac), 4),
            "cohorts": {},
            "alignments": {},
        }

        for cname, plist in cohorts.items():
            n = len(plist)
            if n < 3:
                run_out["cohorts"][cname] = {"n": n}
                continue
            ia = torch.tensor([x[0] for x in plist], dtype=torch.long)
            if_ = torch.tensor([x[1] for x in plist], dtype=torch.long)
            ddB = dB_div[if_] - dB_div[ia]
            ddG = lp_g[if_] - lp_g[ia]
            ddF = lp_f[if_] - lp_f[ia]
            ddA = dA_space[ia] - dA_space[if_]

            f2g = sum(1 for _, _, ra, rf in plist if ra["matches_foil"] is True and rf["matches_gold"] is True)
            g2f = sum(1 for _, _, ra, rf in plist if ra["matches_gold"] is True and rf["matches_foil"] is True)

            layers_data = []
            for l in range(n_layers):
                v_b = ddB[:, l][torch.isfinite(ddB[:, l])]
                v_g = ddG[:, l][torch.isfinite(ddG[:, l])]
                v_f = ddF[:, l][torch.isfinite(ddF[:, l])]
                v_a = ddA[:, l][torch.isfinite(ddA[:, l])]
                layers_data.append(
                    {
                        "layer": l,
                        "ddB_mean": round(v_b.mean().item(), 3) if v_b.numel() else None,
                        "ddB_t": round(paired_t_stat(ddB[:, l]), 2),
                        "ddG_mean": round(v_g.mean().item(), 3) if v_g.numel() else None,
                        "ddF_mean": round(v_f.mean().item(), 3) if v_f.numel() else None,
                        "ddA_mean": round(v_a.mean().item(), 3) if v_a.numel() else None,
                    }
                )
            fin = layers_data[-1]
            print(
                f"  {cname:22s} n={n:3d} F2G:G2F={f2g:2d}:{g2f:2d} | "
                f"fin ddB={fin['ddB_mean']:+6.2f} (t={fin['ddB_t']:+5.1f}, dG={fin['ddG_mean']:+5.2f}, dF={fin['ddF_mean']:+5.2f}) | "
                f"fin ddA={fin['ddA_mean']:+6.2f}"
            )
            run_out["cohorts"][cname] = {"n": n, "f2g": f2g, "g2f": g2f, "layers": layers_data}

        # Residual-shift alignment (GC-deconfounded & top-1 outlier-trimmed on Gemma-3)
        gc_list = cohorts["ALL_GC_nonabs"]
        dh_gc = None
        if len(gc_list) >= 5:
            ia_gc = torch.tensor([x[0] for x in gc_list], dtype=torch.long)
            if_gc = torch.tensor([x[1] for x in gc_list], dtype=torch.long)
            dh_gc = (hl[if_gc].to(torch.float64) - hl[ia_gc].to(torch.float64)).mean(dim=0)

        for cname in ("ALL_conflict_nonabs", "C1_conflict_nonabs", "ALL_SE_nonabs", "ALL_FM_nonabs"):
            plist = cohorts[cname]
            if len(plist) < 5:
                continue
            ia = torch.tensor([x[0] for x in plist], dtype=torch.long)
            if_ = torch.tensor([x[1] for x in plist], dtype=torch.long)
            dh_items = hl[if_].to(torch.float64) - hl[ia].to(torch.float64)
            dh_mean = dh_items.mean(dim=0)
            dh_dec = dh_mean - dh_gc if dh_gc is not None else None
            ddB_fin = dB_div[if_, L] - dB_div[ia, L]

            by_dir = {}
            for dname in DIRS_OF_INTEREST:
                if dname not in run_dirs:
                    continue
                pr_u = run_dirs[dname].get("probe_unit", run_dirs[dname]["diffmean_unit"])
                raw_c, dec_c, item_r = [], [], []
                for l in range(n_layers):
                    drop = top1_coord[l] if rk.startswith("g3_") else None
                    raw_c.append(round(cos_sim(dh_mean[l], pr_u[l], drop_idx=drop), 4))
                    dec_c.append(round(cos_sim(dh_dec[l], pr_u[l], drop_idx=drop), 4) if dh_dec is not None else None)
                    proj = dh_items[:, l, :] @ pr_u[l].to(torch.float64)
                    item_r.append(round(pearson_r(proj, ddB_fin), 3))
                by_dir[dname] = {"raw_cos_pr_trim": raw_c, "dec_gc_cos_pr_trim": dec_c, "item_r_pr": item_r}
            run_out["alignments"][cname] = {"n": len(plist), "by_dir": by_dir}

        all_results[rk] = run_out

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
        print(f"\nSaved Stage 1 raw-tensor pretest -> {out_json}")
    return all_results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage1-dir", type=Path, default=Path("belief_runs/stage1"))
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()
    run_pretest(args.stage1_dir, args.out_json)


if __name__ == "__main__":
    main()
