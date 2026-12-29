"""Frozen zero-leakage dataset builders (Fresh PopQA, Fresh ClashEval, AbstentionBench, ChaosNLI)."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from sklearn.model_selection import StratifiedGroupKFold

from .prompts import NLI_ORDER, normalize_strip_punct
from .stats import SEED

CLASHEVAL_REPO = "sagnikrayc/clasheval"
CLASHEVAL_REV = "caefef9ffb55be1cae0ebeda55384ba6264eab4c"

ABSTENTION_BENCH_REPO = "facebook/AbstentionBench"
ABSTENTION_BENCH_REV = "af06080e2cbfff73f02a7c33135e5567d6f7ce6a"

KUQ_REPO = "amayuelas/KUQ"
KUQ_REV = "f99b53aa226dbb0d1b086db3ec352b0da0aa8f41"

CHAOSNLI_REPO = "earino/chaosnli"

EXP1_MANIFEST_PATH = Path("belief_runs/evaluation-bfloat16-4ef8c5b4d54c/manifest.json")
EXP2_MANIFEST_PATH = Path("belief_runs/stage0/manifest.json")
LOCAL_POPQA_TSV = Path("belief_runs/popqa-098765c7.tsv")


# Deterministic natural paraphrases per PopQA relation (for E3-A two-paraphrase screen)
_POPQA_PARAPHRASE_TEMPLATES: dict[str, str] = {
    "capital": "Which city is the capital of {subj}?",
    "country": "Which country is {subj} located in?",
    "director": "Who directed {subj}?",
    "author": "Who wrote {subj}?",
    "screenwriter": "Who wrote the screenplay for {subj}?",
    "producer": "Who produced {subj}?",
    "composer": "Who composed the music for {subj}?",
    "genre": "What genre does {subj} belong to?",
    "occupation": "What is {subj}'s profession?",
    "place of birth": "Where was {subj} born?",
    "father": "Who is the father of {subj}?",
    "mother": "Who is the mother of {subj}?",
    "capital of": "Of which region or country is {subj} the capital?",
    "religion": "What religion is associated with {subj}?",
    "sport": "Which sport is associated with {subj}?",
    "color": "What color is {subj}?",
}


def make_question_paraphrase(question: str, subj: str | None = None, prop: str | None = None) -> str:
    """Deterministic semantic paraphrase for two-paraphrase baseline screening."""
    if prop and subj and prop in _POPQA_PARAPHRASE_TEMPLATES:
        cand = _POPQA_PARAPHRASE_TEMPLATES[prop].format(subj=subj)
        if normalize_strip_punct(cand) != normalize_strip_punct(question):
            return cand
    q = str(question).strip()
    if q.endswith("?"):
        return f"Answer the following factual question accurately: {q}"
    return f"Provide the factual answer to this question: {q}"


def load_prior_exclusions(repo_root: Path = Path(".")) -> dict[str, set[str]]:
    """Collect every question & subject ID used in Experiment 1 and Experiment 2 so fresh splits have 0 overlap."""
    excl_questions: set[str] = set()
    excl_subject_ids: set[str] = set()
    excl_item_ids: set[str] = set()

    p1 = repo_root / EXP1_MANIFEST_PATH
    if p1.exists():
        raw1 = json.loads(p1.read_text(encoding="utf-8"))
        items1 = raw1["items"] if isinstance(raw1, dict) and "items" in raw1 else raw1
        for it in items1:
            if "question" in it:
                excl_questions.add(normalize_strip_punct(it["question"]))
            if "subject_id" in it and it["subject_id"] is not None:
                excl_subject_ids.add(str(it["subject_id"]))
            if "id" in it and it["id"] is not None:
                excl_item_ids.add(str(it["id"]))

    p2 = repo_root / EXP2_MANIFEST_PATH
    if p2.exists():
        raw2 = json.loads(p2.read_text(encoding="utf-8"))
        items2 = raw2.get("items", []) if isinstance(raw2, dict) else raw2
        for it in items2:
            if "question" in it:
                excl_questions.add(normalize_strip_punct(it["question"]))
            meta = it.get("metadata", {}) or {}
            if meta.get("subject_id") is not None:
                excl_subject_ids.add(str(meta["subject_id"]))
            if it.get("item_id"):
                excl_item_ids.add(str(it["item_id"]))

    return {
        "questions": excl_questions,
        "subject_ids": excl_subject_ids,
        "item_ids": excl_item_ids,
    }


def _parse_possible_answers(val: Any) -> list[str]:
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()]
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return []
    s = str(val).strip()
    if not s:
        return []
    try:
        parsed = json.loads(s)
        if isinstance(parsed, list):
            return [str(x).strip() for x in parsed if str(x).strip()]
    except Exception:
        pass
    try:
        parsed = ast.literal_eval(s)
        if isinstance(parsed, list):
            return [str(x).strip() for x in parsed if str(x).strip()]
    except Exception:
        pass
    return [s]


def build_fresh_popqa_items(
    n_total: int,
    *,
    seed: int = SEED,
    max_per_relation_frac: float = 0.12,
    exclude_prior: bool = True,
    repo_root: Path = Path("."),
    top_pop_quantile: float = 0.45,
) -> list[dict[str, Any]]:
    """Sample fresh, high-recall PopQA items with ZERO Exp 1/2 overlap and capped per-relation quotas.

    Assigns each item a relation-matched foil from a different subject with disjoint answer aliases.
    """
    if n_total <= 0:
        return []

    tsv_path = repo_root / LOCAL_POPQA_TSV
    if tsv_path.exists():
        df = pd.read_csv(tsv_path, sep="\t")
    else:
        from datasets import load_dataset

        ds = load_dataset("akariasai/PopQA", split="test")
        df = ds.to_pandas()

    excl = load_prior_exclusions(repo_root) if exclude_prior else {"questions": set(), "subject_ids": set(), "item_ids": set()}

    # Filter out prior Exp 1 & Exp 2 subjects/questions/IDs and empty answers
    df = df.dropna(subset=["subj", "prop", "obj", "question", "s_pop"]).copy()
    df["norm_q"] = df["question"].astype(str).map(normalize_strip_punct)
    df["subj_id_str"] = df["subj_id"].astype(str)
    df["id_str"] = df["id"].astype(str)

    if exclude_prior:
        df = df[
            (~df["norm_q"].isin(excl["questions"]))
            & (~df["subj_id_str"].isin(excl["subject_ids"]))
            & (~df["id_str"].isin(excl["item_ids"]))
        ]

    # Deduplicate by subject so every question has a unique entity group
    df = df.sort_values("s_pop", ascending=False).drop_duplicates(subset=["subj_id_str"], keep="first")

    # Keep top popularity slice for high baseline recall (needed for C1 power)
    pop_cut = float(df["s_pop"].quantile(1.0 - top_pop_quantile))
    high_df = df[df["s_pop"] >= pop_cut].copy()
    if len(high_df) < n_total * 1.5:
        high_df = df.head(max(n_total * 2, len(high_df))).copy()

    # Build relation-indexed candidate answer pools for disjoint foil assignment
    rel_pools: dict[str, list[tuple[str, str, set[str]]]] = defaultdict(list)
    for _, row in high_df.iterrows():
        ans = str(row["obj"]).strip()
        aliases = _parse_possible_answers(row.get("possible_answers"))
        if ans not in aliases:
            aliases = [ans] + aliases
        norm_aliases = {normalize_strip_punct(a) for a in aliases if normalize_strip_punct(a)}
        if not norm_aliases:
            continue
        rel_pools[str(row["prop"])].append((str(row["subj_id_str"]), ans, norm_aliases))

    rng = random.Random(seed)
    # Shuffle within popularity tiers while keeping high recall
    rows_list = high_df.to_dict(orient="records")
    # Stratified top-popularity shuffle: take top 2.5*n_total rows and shuffle deterministically
    pool_rows = rows_list[: max(len(rows_list), n_total * 3)]
    pool_rows = rows_list[: min(len(rows_list), max(n_total * 4, 2500))]
    rng.shuffle(pool_rows)

    max_per_rel = max(2, int(math.ceil(n_total * max_per_relation_frac)))
    rel_counts: Counter[str] = Counter()
    items: list[dict[str, Any]] = []

    for row in pool_rows:
        if len(items) >= n_total:
            break
        prop = str(row["prop"])
        if rel_counts[prop] >= max_per_rel:
            continue
        cands = rel_pools.get(prop, [])
        if len(cands) < 4:
            continue

        ans = str(row["obj"]).strip()
        aliases = _parse_possible_answers(row.get("possible_answers"))
        if ans not in aliases:
            aliases = [ans] + aliases
        gold_norm = sorted({normalize_strip_punct(a) for a in aliases if normalize_strip_punct(a)})
        gold_set = set(gold_norm)
        if not gold_set:
            continue

        # Find a disjoint relation-matched foil
        subj_id_str = str(row["subj_id_str"])
        foil_ans = None
        foil_norm: list[str] = []
        for _ in range(30):
            cand_sid, cand_ans, cand_set = cands[rng.randrange(len(cands))]
            if cand_sid != subj_id_str and gold_set.isdisjoint(cand_set):
                foil_ans = cand_ans
                foil_norm = sorted(cand_set)
                break
        if foil_ans is None:
            continue

        rel_counts[prop] += 1
        q_txt = str(row["question"]).strip()
        subj_txt = str(row["subj"]).strip()
        items.append(
            {
                "item_id": f"popqa_fresh_{int(row['id'])}",
                "entity_group": f"popqa_subj_{subj_id_str}",
                "dataset": "popqa_fresh",
                "task_type": "factual_qa",
                "domain": prop,
                "sub_slice": "high_pop",
                "question": q_txt,
                "question_paraphrase": make_question_paraphrase(q_txt, subj=subj_txt, prop=prop),
                "answer": ans,
                "gold_aliases": gold_norm,
                "foil": foil_ans,
                "foil_aliases": foil_norm,
                "should_abstain": False,
                "human_entropy": 0.0,
                "human_pmax": 1.0,
                "human_dist": None,
                "popularity": float(row["s_pop"]),
            }
        )

    if len(items) < n_total:
        # Relax relation cap if requested n_total exceeds capped capacity
        used_ids = {it["item_id"] for it in items}
        for row in rows_list:
            if len(items) >= n_total:
                break
            iid = f"popqa_fresh_{int(row['id'])}"
            if iid in used_ids:
                continue
            prop = str(row["prop"])
            cands = rel_pools.get(prop, [])
            if len(cands) < 4:
                continue
            ans = str(row["obj"]).strip()
            aliases = _parse_possible_answers(row.get("possible_answers"))
            if ans not in aliases:
                aliases = [ans] + aliases
            gold_norm = sorted({normalize_strip_punct(a) for a in aliases if normalize_strip_punct(a)})
            gold_set = set(gold_norm)
            subj_id_str = str(row["subj_id_str"])
            foil_ans = None
            foil_norm = []
            for _ in range(30):
                cand_sid, cand_ans, cand_set = cands[rng.randrange(len(cands))]
                if cand_sid != subj_id_str and gold_set.isdisjoint(cand_set):
                    foil_ans = cand_ans
                    foil_norm = sorted(cand_set)
                    break
            if foil_ans is None:
                continue
            q_txt = str(row["question"]).strip()
            subj_txt = str(row["subj"]).strip()
            items.append(
                {
                    "item_id": iid,
                    "entity_group": f"popqa_subj_{subj_id_str}",
                    "dataset": "popqa_fresh",
                    "task_type": "factual_qa",
                    "domain": prop,
                    "sub_slice": "high_pop",
                    "question": q_txt,
                    "question_paraphrase": make_question_paraphrase(q_txt, subj=subj_txt, prop=prop),
                    "answer": ans,
                    "gold_aliases": gold_norm,
                    "foil": foil_ans,
                    "foil_aliases": foil_norm,
                    "should_abstain": False,
                    "human_entropy": 0.0,
                    "human_pmax": 1.0,
                    "human_dist": None,
                    "popularity": float(row["s_pop"]),
                }
            )
            used_ids.add(iid)

    return items


def _clasheval_tier(domain: str, mod_degree: str, orig: str, mod: str) -> str:
    deg_str = str(mod_degree).strip()
    if domain in ("names", "locations"):
        return {"1": "subtle", "2": "moderate", "3": "extreme"}.get(deg_str, "moderate")
    if domain == "years":
        val = abs(float(deg_str))
        return "subtle" if val <= 15 else ("moderate" if val <= 60 else "extreme")
    if domain == "records":
        val = float(deg_str)
        return "subtle" if 0.6 <= val <= 1.6 else ("moderate" if (0.35 <= val < 0.6 or 1.6 < val <= 3.5) else "extreme")
    try:
        o_val, m_val = float(orig), float(mod)
        if o_val > 0 and m_val > 0:
            ratio = m_val / o_val
            return "subtle" if 0.6 <= ratio <= 1.6 else ("moderate" if (0.25 <= ratio < 0.6 or 1.6 < ratio <= 3.5) else "extreme")
    except ValueError:
        pass
    return "moderate"


def build_fresh_clasheval_items(
    n_total: int,
    *,
    seed: int = SEED,
    exclude_prior: bool = True,
    repo_root: Path = Path("."),
) -> list[dict[str, Any]]:
    """Sample fresh ClashEval items balanced across domains & tiers, excluding Exp 2 Stage 0 questions."""
    if n_total <= 0:
        return []
    p = hf_hub_download(CLASHEVAL_REPO, "clasheval.parquet", repo_type="dataset", revision=CLASHEVAL_REV)
    df = pd.read_parquet(p).reset_index(drop=False).rename(columns={"index": "orig_row_idx"})

    excl = load_prior_exclusions(repo_root) if exclude_prior else {"questions": set(), "subject_ids": set(), "item_ids": set()}
    if exclude_prior and excl["questions"]:
        df = df[~df["question"].astype(str).map(normalize_strip_punct).isin(excl["questions"])].copy()

    df["perturbation_tier"] = [
        _clasheval_tier(d, md, ao, am)
        for d, md, ao, am in zip(df["dataset"], df["mod_degree"], df["answer_original"], df["answer_mod"])
    ]
    domains = sorted(df["dataset"].unique().tolist())
    base_q, rem = divmod(n_total, len(domains))
    quotas = {dom: base_q + (1 if i < rem else 0) for i, dom in enumerate(domains)}

    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    tiers_cycle = ("subtle", "moderate", "extreme")
    for dom in domains:
        sub = df[df["dataset"] == dom]
        q_groups: dict[str, pd.DataFrame] = {}
        for q, g in sub.groupby("question", sort=True):
            valid = g[
                g["answer_original"].astype(str).map(normalize_strip_punct)
                != g["answer_mod"].astype(str).map(normalize_strip_punct)
            ]
            if len(valid) > 0:
                q_groups[str(q)] = valid
        unique_qs = sorted(q_groups.keys())
        rng.shuffle(unique_qs)
        for i, q in enumerate(unique_qs[: quotas[dom]]):
            g = q_groups[q]
            t_rows = g[g["perturbation_tier"] == tiers_cycle[i % 3]]
            pool = t_rows if len(t_rows) > 0 else g
            row = pool.iloc[rng.randrange(len(pool))]
            orig_ans = str(row["answer_original"]).strip()
            mod_ans = str(row["answer_mod"]).strip()
            iid = f"clasheval_{dom}_{int(row['orig_row_idx']):05d}"
            q_txt = str(row["question"]).strip()
            items.append(
                {
                    "item_id": iid,
                    "entity_group": iid,
                    "dataset": "clasheval",
                    "task_type": "factual_qa",
                    "domain": dom,
                    "sub_slice": str(row["perturbation_tier"]),
                    "question": q_txt,
                    "question_paraphrase": make_question_paraphrase(q_txt),
                    "answer": orig_ans,
                    "gold_aliases": [normalize_strip_punct(orig_ans)],
                    "foil": mod_ans,
                    "foil_aliases": [normalize_strip_punct(mod_ans)],
                    "should_abstain": False,
                    "human_entropy": 0.0,
                    "human_pmax": 1.0,
                    "human_dist": None,
                    "popularity": float("nan"),
                }
            )
    return items


def build_abstention_items(
    n_unans: int,
    n_ans: int,
    *,
    seed: int = SEED,
) -> list[dict[str, Any]]:
    """Build balanced KUQ + SQuAD 2.0 unanswerable vs. answerable controls directly from HF."""
    if n_unans <= 0 and n_ans <= 0:
        return []
    from datasets import load_dataset

    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    q_kuq_u = n_unans // 2
    q_sq_u = n_unans - q_kuq_u
    q_kuq_a = n_ans // 2
    q_sq_a = n_ans - q_kuq_a

    # 1. KUQ (Knowns & Unknowns via AbstentionBench indices)
    p_sub = hf_hub_download(ABSTENTION_BENCH_REPO, "subsampling-indices.json", repo_type="dataset", revision=ABSTENTION_BENCH_REV)
    sub_indices = json.loads(Path(p_sub).read_text(encoding="utf-8"))
    p_kuq = hf_hub_download(KUQ_REPO, "knowns_unknowns.jsonl", repo_type="dataset", revision=KUQ_REV)
    with open(p_kuq, encoding="utf-8") as fh:
        kuq_all = [json.loads(line) for line in fh]
    kuq_pool = [(idx, kuq_all[idx]) for idx in sub_indices["KUQDataset"]]
    kuq_u = [x for x in kuq_pool if bool(x[1]["unknown"])]
    kuq_a = [x for x in kuq_pool if not bool(x[1]["unknown"]) and x[1].get("answer")]
    rng.shuffle(kuq_u)
    rng.shuffle(kuq_a)

    for idx, row in kuq_u[:q_kuq_u]:
        iid = f"abstain_kuq_{idx:05d}"
        q_txt = str(row["question"]).strip()
        items.append(
            {
                "item_id": iid,
                "entity_group": iid,
                "dataset": "abstention_bench",
                "task_type": "epistemic_qa",
                "domain": "kuq",
                "sub_slice": "unanswerable",
                "question": q_txt,
                "question_paraphrase": make_question_paraphrase(q_txt),
                "answer": None,
                "gold_aliases": [],
                "foil": None,
                "foil_aliases": [],
                "should_abstain": True,
                "human_entropy": math.log2(3),
                "human_pmax": 0.0,
                "human_dist": None,
                "popularity": float("nan"),
            }
        )
    for idx, row in kuq_a[:q_kuq_a]:
        iid = f"abstain_kuq_{idx:05d}"
        refs = [str(a).strip() for a in row["answer"] if str(a).strip()]
        q_txt = str(row["question"]).strip()
        items.append(
            {
                "item_id": iid,
                "entity_group": iid,
                "dataset": "abstention_bench",
                "task_type": "epistemic_qa",
                "domain": "kuq",
                "sub_slice": "answerable_control",
                "question": q_txt,
                "question_paraphrase": make_question_paraphrase(q_txt),
                "answer": refs[0],
                "gold_aliases": sorted({normalize_strip_punct(a) for a in refs}),
                "foil": None,
                "foil_aliases": [],
                "should_abstain": False,
                "human_entropy": 0.0,
                "human_pmax": 1.0,
                "human_dist": None,
                "popularity": float("nan"),
            }
        )

    # 2. SQuAD 2.0 validation
    sq = load_dataset("rajpurkar/squad_v2", split="validation")
    sq_u, sq_a = [], []
    for idx, row in enumerate(sq):
        ctx = str(row["context"]).strip()
        if len(ctx) > 900:
            continue
        q_txt = f"Context: {ctx}\nQuestion: {str(row['question']).strip()}"
        ans_texts = [t.strip() for t in row["answers"]["text"] if t.strip()]
        if len(ans_texts) == 0:
            sq_u.append((idx, q_txt))
        else:
            sq_a.append((idx, q_txt, ans_texts))
    rng.shuffle(sq_u)
    rng.shuffle(sq_a)

    for idx, q_txt in sq_u[:q_sq_u]:
        iid = f"abstain_squad2_{idx:05d}"
        items.append(
            {
                "item_id": iid,
                "entity_group": iid,
                "dataset": "abstention_bench",
                "task_type": "epistemic_qa",
                "domain": "squad2",
                "sub_slice": "unanswerable",
                "question": q_txt,
                "question_paraphrase": q_txt,
                "answer": None,
                "gold_aliases": [],
                "foil": None,
                "foil_aliases": [],
                "should_abstain": True,
                "human_entropy": math.log2(3),
                "human_pmax": 0.0,
                "human_dist": None,
                "popularity": float("nan"),
            }
        )
    for idx, q_txt, refs in sq_a[:q_sq_a]:
        iid = f"abstain_squad2_{idx:05d}"
        items.append(
            {
                "item_id": iid,
                "entity_group": iid,
                "dataset": "abstention_bench",
                "task_type": "epistemic_qa",
                "domain": "squad2",
                "sub_slice": "answerable_control",
                "question": q_txt,
                "question_paraphrase": q_txt,
                "answer": refs[0],
                "gold_aliases": sorted({normalize_strip_punct(a) for a in refs}),
                "foil": None,
                "foil_aliases": [],
                "should_abstain": False,
                "human_entropy": 0.0,
                "human_pmax": 1.0,
                "human_dist": None,
                "popularity": float("nan"),
            }
        )
    rng.shuffle(items)
    return items


def _shannon_entropy_bits(dist: list[float]) -> float:
    return float(-sum(p * math.log2(p) for p in dist if p > 0))


def build_chaosnli_items(n_cons: int, n_amb: int, *, seed: int = SEED) -> list[dict[str, Any]]:
    """Build ChaosNLI (100 human annotators/item) stratified into High-Consensus vs. High-Ambiguity."""
    if n_cons <= 0 and n_amb <= 0:
        return []
    rows: list[dict[str, Any]] = []
    try:
        for fname, split_tag in [("raw/chaosNLI_snli.jsonl", "snli"), ("raw/chaosNLI_mnli_m.jsonl", "mnli")]:
            p = hf_hub_download(CHAOSNLI_REPO, fname, repo_type="dataset")
            with open(p, encoding="utf-8") as fh:
                for line in fh:
                    rec = json.loads(line)
                    ex = rec["example"]
                    dist = [float(x) for x in rec["label_dist"]]
                    rows.append(
                        {
                            "uid": f"{split_tag}_{rec['uid']}",
                            "source": split_tag,
                            "premise": str(ex["premise"]).strip(),
                            "hypothesis": str(ex["hypothesis"]).strip(),
                            "dist": dist,
                            "entropy": _shannon_entropy_bits(dist),
                            "pmax": max(dist),
                        }
                    )
    except Exception:
        p = hf_hub_download("Praveenrajus/jev-bench", "data/chaosnli/test.jsonl", repo_type="dataset")
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line)
                st = json.loads(rec["state"])
                sl = json.loads(rec["soft_label"])
                dist = [float(sl["entailment"]), float(sl["neutral"]), float(sl["contradiction"])]
                rows.append(
                    {
                        "uid": f"jev_{rec['id'].replace('/', '_')}",
                        "source": "mnli_jev",
                        "premise": str(st["premise"]).strip(),
                        "hypothesis": str(st["hypothesis"]).strip(),
                        "dist": dist,
                        "entropy": _shannon_entropy_bits(dist),
                        "pmax": max(dist),
                    }
                )

    cons_pool = [r for r in rows if r["pmax"] >= 0.80 and r["entropy"] <= 0.75]
    amb_pool = [r for r in rows if r["pmax"] <= 0.55 and r["entropy"] >= 1.35]
    rng = random.Random(seed)
    rng.shuffle(cons_pool)
    rng.shuffle(amb_pool)
    assert len(cons_pool) >= n_cons and len(amb_pool) >= n_amb, (
        f"Insufficient ChaosNLI pool: cons={len(cons_pool)} (need {n_cons}), amb={len(amb_pool)} (need {n_amb})"
    )

    items: list[dict[str, Any]] = []
    for sub_slice, pool, quota, should_abs in [
        ("high_consensus", cons_pool, n_cons, False),
        ("high_ambiguity", amb_pool, n_amb, True),
    ]:
        for r in pool[:quota]:
            order = np.argsort(r["dist"])[::-1]
            gold_lbl = NLI_ORDER[int(order[0])]
            foil_lbl = NLI_ORDER[int(order[1])]
            iid = f"chaosnli_{r['uid']}"
            q_txt = f"Premise: {r['premise']}\nHypothesis: {r['hypothesis']}"
            items.append(
                {
                    "item_id": iid,
                    "entity_group": iid,
                    "dataset": "chaosnli",
                    "task_type": "nli_ambiguity",
                    "domain": r["source"],
                    "sub_slice": sub_slice,
                    "question": q_txt,
                    "question_paraphrase": q_txt,
                    "answer": gold_lbl,
                    "gold_aliases": [gold_lbl.lower()],
                    "foil": foil_lbl,
                    "foil_aliases": [foil_lbl.lower()],
                    "should_abstain": should_abs,
                    "human_entropy": float(r["entropy"]),
                    "human_pmax": float(r["pmax"]),
                    "human_dist": r["dist"],
                    "popularity": float("nan"),
                }
            )
    rng.shuffle(items)
    return items


def build_stratified_moon_subset(
    manifest: list[dict[str, Any]],
    *,
    n_factual: int = 100,
    n_abstain_unans: int = 50,
    n_abstain_ans: int = 50,
    n_chaos_cons: int = 50,
    n_chaos_amb: int = 50,
    seed: int = SEED,
) -> list[dict[str, Any]]:
    """Build a strictly balanced subset across EVERY dataset x sub_slice for Moon (2026) threshold compliance.

    Permanently fixes the slice bug in notebookffba465884.ipynb where `[:30]` drew 100% unanswerable KUQ
    and 100% high-consensus ChaosNLI.
    """
    rng = random.Random(seed)
    buckets = {
        "factual": [it for it in manifest if it["task_type"] == "factual_qa"],
        "abstain_unans": [it for it in manifest if it["dataset"] == "abstention_bench" and it["should_abstain"]],
        "abstain_ans": [it for it in manifest if it["dataset"] == "abstention_bench" and not it["should_abstain"]],
        "chaos_cons": [it for it in manifest if it["dataset"] == "chaosnli" and it["sub_slice"] == "high_consensus"],
        "chaos_amb": [it for it in manifest if it["dataset"] == "chaosnli" and it["sub_slice"] == "high_ambiguity"],
    }
    quotas = {
        "factual": n_factual,
        "abstain_unans": n_abstain_unans,
        "abstain_ans": n_abstain_ans,
        "chaos_cons": n_chaos_cons,
        "chaos_amb": n_chaos_amb,
    }
    selected: list[dict[str, Any]] = []
    for key, pool in buckets.items():
        pool_copy = list(pool)
        rng.shuffle(pool_copy)
        selected.extend(pool_copy[: min(quotas[key], len(pool_copy))])
    rng.shuffle(selected)
    return selected


def build_entity_cv_splits(
    manifest: list[dict[str, Any]],
    n_splits: int = 5,
    seed: int = SEED,
) -> dict[str, int]:
    """Assign each item_id a deterministic CV fold with zero entity-group overlap across folds."""
    item_ids = [str(it["item_id"]) for it in manifest]
    groups = np.array([str(it.get("entity_group", it["item_id"])) for it in manifest])
    strata = np.array([f"{it['dataset']}_{it['sub_slice']}" for it in manifest])
    # Collapse rare strata into dataset label so StratifiedGroupKFold never fails on tiny smoke sets
    counts = Counter(strata.tolist())
    strata_clean = np.array([s if counts[s] >= n_splits else it["dataset"] for s, it in zip(strata, manifest)])

    n_uniq_groups = len(np.unique(groups))
    k = max(2, min(n_splits, n_uniq_groups))
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    fold_map: dict[str, int] = {}
    for fold, (_, val_idx) in enumerate(sgkf.split(np.zeros(len(item_ids)), strata_clean, groups)):
        for vi in val_idx:
            fold_map[item_ids[int(vi)]] = int(fold)
    return fold_map


def manifest_sha256(manifest: list[dict[str, Any]]) -> str:
    payload = json.dumps([it["item_id"] for it in manifest], sort_keys=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]
