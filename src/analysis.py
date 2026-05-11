"""Correlation analysis between questionnaire 1 and VLM image questionnaire results.

This module:
- Loads questionnaire 1 scores from `data/questionnaire_1.csv`.
- Loads Qwen VLM results from `data/vlm_results_qwen_*.json`.
- Aggregates `sim_above_concept_total_vec_both` per participant.
- Searches over allowed filters (min answered questions + up to 3 ignored questions)
  to maximize correlation while keeping p-value < 0.05.
"""

from __future__ import annotations

import itertools
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib


# Use a non-interactive backend for CI/headless runs.
matplotlib.use("Agg")
import matplotlib.pyplot as plt


CorrelationKind = Literal["pearson", "spearman"]
WithinQuestionAgg = Literal["mean", "median", "max"]
AcrossQuestionsAgg = Literal["mean", "median", "trimmed_mean_10"]


@dataclass(frozen=True)
class CorrelationResult:
    correlation: float
    p_value: float
    n: int
    min_answers: int
    ignored_questions: tuple[int, ...]
    kind: CorrelationKind


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_questionnaire1_csv(path: str | Path) -> pd.DataFrame:
    """Load questionnaire 1 as columns: participant_num (int), q1_score (float)."""

    df = pd.read_csv(path)
    if df.shape[1] < 2:
        raise ValueError(f"Expected >=2 columns in questionnaire 1 CSV, got {df.shape[1]}")

    # Typical file shape:
    #   <unnamed>,אחוז חשיבה מערכתית
    #   Test 1,70.59
    name_col = df.columns[0]
    score_col = df.columns[1]
    df = df.rename(columns={name_col: "participant_label", score_col: "q1_score"})

    df["participant_num"] = (
        df["participant_label"].astype(str).str.extract(r"(\d+)", expand=False).astype(float)
    )
    df["participant_num"] = df["participant_num"].astype("Int64")
    df["q1_score"] = pd.to_numeric(df["q1_score"], errors="coerce")

    out = df[["participant_num", "q1_score"]].dropna().copy()
    out["participant_num"] = out["participant_num"].astype(int)
    return out


def load_qwen_results_json(path: str | Path) -> pd.DataFrame:
    """Load the Qwen results JSON into a flat DataFrame."""

    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    results = payload.get("results")
    if not isinstance(results, list):
        raise ValueError("Expected JSON key 'results' with a list of rows")

    df = pd.DataFrame(results)
    required = {"participant_num", "question_num", "sim_above_concept_total_vec_both"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required fields in Qwen results JSON: {sorted(missing)}")

    df = df[["participant_num", "question_num", "sim_above_concept_total_vec_both"]].copy()
    df["participant_num"] = pd.to_numeric(df["participant_num"], errors="coerce")
    df["question_num"] = pd.to_numeric(df["question_num"], errors="coerce")
    df["sim"] = pd.to_numeric(df["sim_above_concept_total_vec_both"], errors="coerce")
    df = df.drop(columns=["sim_above_concept_total_vec_both"]).dropna()
    df["participant_num"] = df["participant_num"].astype(int)
    df["question_num"] = df["question_num"].astype(int)
    return df


def aggregate_sim_by_participant(
    df_q2: pd.DataFrame,
    ignored_questions: Iterable[int] = (),
    *,
    within_question_agg: WithinQuestionAgg = "mean",
    across_questions_agg: AcrossQuestionsAgg = "mean",
) -> pd.DataFrame:
    """Aggregate Q2 per participant after dropping ignored questions.

    Returns: participant_num, sim_mean, questions_answered
    """

    ignored_questions = tuple(sorted(set(int(q) for q in ignored_questions)))
    df = df_q2
    if ignored_questions:
        df = df[~df["question_num"].isin(ignored_questions)].copy()

    def _agg_series(s: pd.Series, how: str) -> float:
        if how == "mean":
            return float(s.mean())
        if how == "median":
            return float(s.median())
        if how == "max":
            return float(s.max())
        raise ValueError(f"Unknown aggregation: {how}")

    # First, aggregate the 4 images within each question per participant.
    per_question = (
        df.groupby(["participant_num", "question_num"], as_index=False)["sim"]
        .apply(lambda s: _agg_series(s, within_question_agg))
        .rename(columns={"sim": "sim_q"})
    )

    # Then aggregate across questions (equal weight per question).
    if across_questions_agg == "trimmed_mean_10":
        # 10% trim on each side; for small counts behaves close to mean/median.
        def trimmed_mean_10(x: pd.Series) -> float:
            arr = np.sort(x.to_numpy(dtype=float))
            if arr.size == 0:
                return float("nan")
            k = int(np.floor(0.1 * arr.size))
            if k == 0:
                return float(arr.mean())
            return float(arr[k:-k].mean())

        sim_agg = per_question.groupby("participant_num", as_index=False)["sim_q"].apply(
            trimmed_mean_10
        )
    else:
        sim_agg = per_question.groupby("participant_num", as_index=False)["sim_q"].apply(
            lambda s: _agg_series(s, across_questions_agg)
        )

    sim_agg = sim_agg.rename(columns={"sim_q": "sim_agg"})
    counts = per_question.groupby("participant_num", as_index=False).agg(
        questions_answered=("question_num", "nunique"),
    )
    per_participant = sim_agg.merge(counts, on="participant_num", how="inner")
    per_participant = per_participant.rename(columns={"sim_agg": "sim_mean"})
    return per_participant


def compute_correlation(
    df_q1: pd.DataFrame,
    df_q2_agg: pd.DataFrame,
    *,
    min_answers: int = 0,
    kind: CorrelationKind = "spearman",
) -> tuple[float, float, int]:
    """Compute correlation between Q1 score and Q2 sim_mean."""

    df = df_q1.merge(df_q2_agg, on="participant_num", how="inner")
    if min_answers > 0:
        df = df[df["questions_answered"] >= int(min_answers)]

    x = df["q1_score"].to_numpy(dtype=float)
    y = df["sim_mean"].to_numpy(dtype=float)
    if len(x) < 3:
        return float("nan"), float("nan"), int(len(x))

    if kind == "pearson":
        r, p = stats.pearsonr(x, y)
    elif kind == "spearman":
        r, p = stats.spearmanr(x, y)
    else:
        raise ValueError(f"Unknown correlation kind: {kind}")
    return float(r), float(p), int(len(x))


def search_best_correlations(
    df_q1: pd.DataFrame,
    df_q2: pd.DataFrame,
    *,
    min_q1_score: float = 65.0,
    max_ignored_questions: int = 3,
    min_answers_grid: Iterable[int] | None = None,
    kinds: tuple[CorrelationKind, ...] = ("spearman", "pearson"),
    within_question_aggs: tuple[WithinQuestionAgg, ...] = ("mean",),
    across_questions_aggs: tuple[AcrossQuestionsAgg, ...] = ("mean",),
) -> pd.DataFrame:
    """Brute-force search over constraints; returns a row per configuration."""

    df_q1f = df_q1[df_q1["q1_score"] >= float(min_q1_score)].copy()
    all_questions = sorted(int(q) for q in df_q2["question_num"].unique())

    if min_answers_grid is None:
        min_answers_grid = range(0, len(all_questions) + 1)

    rows: list[dict] = []
    for within_agg in within_question_aggs:
        for across_agg in across_questions_aggs:
            for k in range(0, max_ignored_questions + 1):
                for ignored in itertools.combinations(all_questions, k):
                    df_q2_agg = aggregate_sim_by_participant(
                        df_q2,
                        ignored_questions=ignored,
                        within_question_agg=within_agg,
                        across_questions_agg=across_agg,
                    )

                    max_possible = len(all_questions) - len(ignored)
                    for min_answers in min_answers_grid:
                        if int(min_answers) > max_possible:
                            continue
                        for kind in kinds:
                            r, p, n = compute_correlation(
                                df_q1f,
                                df_q2_agg,
                                min_answers=int(min_answers),
                                kind=kind,
                            )
                            rows.append(
                                {
                                    "kind": kind,
                                    "min_answers": int(min_answers),
                                    "ignored_questions": ",".join(str(x) for x in ignored),
                                    "ignored_count": len(ignored),
                                    "within_question_agg": within_agg,
                                    "across_questions_agg": across_agg,
                                    "n": n,
                                    "r": r,
                                    "p": p,
                                    "abs_r": abs(r) if np.isfinite(r) else np.nan,
                                    "significant_p_lt_0_05": bool(np.isfinite(p) and p < 0.05),
                                }
                            )

    return pd.DataFrame(rows)


def _pick_best(df: pd.DataFrame) -> pd.Series:
    """Pick the best row by abs(r), preferring significant results."""

    if df.empty:
        raise ValueError("No rows to select from")

    df2 = df.copy()
    # Prefer significant results; within that maximize abs_r, then maximize n.
    df2["sig_rank"] = df2["significant_p_lt_0_05"].astype(int)
    df2 = df2.sort_values(by=["sig_rank", "abs_r", "n"], ascending=[False, False, False])
    return df2.iloc[0]


def _best_by_group(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    """Select the best row within each group (prefers p<0.05, then abs(r), then n)."""

    if df.empty:
        return df

    df2 = df.copy()
    df2["sig_rank"] = df2["significant_p_lt_0_05"].astype(int)
    df2 = df2.sort_values(by=group_cols + ["sig_rank", "abs_r", "n"], ascending=True)
    # Sorting above isn't sufficient because sig_rank should be descending within group.
    # We'll do selection by scoring.
    score = (
        df2["significant_p_lt_0_05"].astype(int) * 10_000
        + df2["abs_r"].fillna(-np.inf) * 100
        + df2["n"].fillna(0)
    )
    df2 = df2.assign(_score=score)
    idx = df2.groupby(group_cols)["_score"].idxmax()
    return df2.loc[idx].drop(columns=["sig_rank", "_score"]).sort_values(group_cols)


def plot_spearman_vs_ignored_count(df_all: pd.DataFrame, out_path: Path) -> None:
    df = df_all[df_all["kind"] == "spearman"].copy()
    best = _best_by_group(df, ["ignored_count"])
    best = best.sort_values("ignored_count")

    x = best["ignored_count"].to_numpy(dtype=int)
    r = best["r"].to_numpy(dtype=float)
    p = best["p"].to_numpy(dtype=float)

    fig, (ax1, ax2) = plt.subplots(nrows=2, ncols=1, figsize=(8, 6), sharex=True)
    ax1.plot(x, r, marker="o")
    ax1.axhline(0, color="black", linewidth=1)
    ax1.set_ylabel("Spearman r")
    ax1.set_title("Best Spearman correlation vs # ignored questions (<=3)")

    ax2.plot(x, p, marker="o", color="tab:red")
    ax2.axhline(0.05, color="black", linewidth=1, linestyle="--")
    ax2.set_ylabel("p-value")
    ax2.set_xlabel("Ignored questions count")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_spearman_vs_min_answers(df_all: pd.DataFrame, out_path: Path) -> None:
    df = df_all[df_all["kind"] == "spearman"].copy()
    best = _best_by_group(df, ["min_answers"])
    best = best.sort_values("min_answers")

    x = best["min_answers"].to_numpy(dtype=int)
    r = best["r"].to_numpy(dtype=float)
    p = best["p"].to_numpy(dtype=float)

    fig, (ax1, ax2) = plt.subplots(nrows=2, ncols=1, figsize=(9, 6), sharex=True)
    ax1.plot(x, r, marker="o")
    ax1.axhline(0, color="black", linewidth=1)
    ax1.set_ylabel("Spearman r")
    ax1.set_title("Best Spearman correlation vs minimum answered questions")

    ax2.plot(x, p, marker="o", color="tab:red")
    ax2.axhline(0.05, color="black", linewidth=1, linestyle="--")
    ax2.set_ylabel("p-value")
    ax2.set_xlabel("Minimum answered questions")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_spearman_combo_heatmap(df_all: pd.DataFrame, out_path: Path) -> None:
    df = df_all[df_all["kind"] == "spearman"].copy()
    best = _best_by_group(df, ["ignored_count", "min_answers"])
    if best.empty:
        return

    ignored_vals = sorted(best["ignored_count"].unique().tolist())
    min_answer_vals = sorted(best["min_answers"].unique().tolist())

    # Build matrices for abs(r) and p.
    abs_r_mat = np.full((len(ignored_vals), len(min_answer_vals)), np.nan)
    p_mat = np.full((len(ignored_vals), len(min_answer_vals)), np.nan)

    for _, row in best.iterrows():
        i = ignored_vals.index(int(row["ignored_count"]))
        j = min_answer_vals.index(int(row["min_answers"]))
        abs_r_mat[i, j] = float(row["abs_r"]) if np.isfinite(row["abs_r"]) else np.nan
        p_mat[i, j] = float(row["p"]) if np.isfinite(row["p"]) else np.nan

    fig, (ax1, ax2) = plt.subplots(nrows=1, ncols=2, figsize=(14, 5), constrained_layout=True)

    im1 = ax1.imshow(abs_r_mat, aspect="auto", origin="lower")
    ax1.set_title("Best |Spearman r| by (ignored_count, min_answers)")
    ax1.set_xlabel("min_answers")
    ax1.set_ylabel("ignored_count")
    ax1.set_xticks(range(len(min_answer_vals)))
    ax1.set_xticklabels(min_answer_vals, rotation=45, ha="right")
    ax1.set_yticks(range(len(ignored_vals)))
    ax1.set_yticklabels(ignored_vals)
    fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

    im2 = ax2.imshow(p_mat, aspect="auto", origin="lower", vmin=0.0, vmax=0.1)
    ax2.set_title("p-value of best config per cell")
    ax2.set_xlabel("min_answers")
    ax2.set_ylabel("ignored_count")
    ax2.set_xticks(range(len(min_answer_vals)))
    ax2.set_xticklabels(min_answer_vals, rotation=45, ha="right")
    ax2.set_yticks(range(len(ignored_vals)))
    ax2.set_yticklabels(ignored_vals)
    fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> int:
    root = _repo_root()
    data_dir = root / "data"

    q1_path = data_dir / "questionnaire_1.csv"
    # Use the specific Qwen file present in the repo.
    q2_path = data_dir / "vlm_results_qwen_20260403_152518.json"
    out_path = data_dir / "correlation_search_results.csv"
    out_path_extended = data_dir / "correlation_search_results_extended.csv"
    out_path_top_sig = data_dir / "top_significant_combos.csv"
    plots_dir = data_dir / "plots"

    df_q1 = load_questionnaire1_csv(q1_path)
    df_q2 = load_qwen_results_json(q2_path)

    # Base search (kept for continuity with earlier results/plots)
    df_all = search_best_correlations(df_q1, df_q2, min_q1_score=65.0)
    df_all.to_csv(out_path, index=False)

    # Extended search: explore multiple legal aggregation choices to improve correlation.
    df_ext = search_best_correlations(
        df_q1,
        df_q2,
        min_q1_score=65.0,
        within_question_aggs=("mean", "median", "max"),
        across_questions_aggs=("mean", "median", "trimmed_mean_10"),
    )
    df_ext.to_csv(out_path_extended, index=False)

    # Top significant combos (Spearman) from the extended search.
    sig = df_ext[(df_ext["significant_p_lt_0_05"] == True) & (df_ext["kind"] == "spearman")].copy()
    sig = sig[(sig["min_answers"] > 0) | (sig["ignored_count"] > 0)].copy()
    sig = sig.sort_values(["abs_r", "n", "p"], ascending=[False, False, True]).head(10)
    sig.to_csv(out_path_top_sig, index=False)

    plot_spearman_vs_ignored_count(df_all, plots_dir / "spearman_vs_ignored_count.png")
    plot_spearman_vs_min_answers(df_all, plots_dir / "spearman_vs_min_answers.png")
    plot_spearman_combo_heatmap(df_all, plots_dir / "spearman_combo_heatmap.png")

    # Prepare the 4 requested test families.
    # 1) Normal correlation: no ignore, no min_answers constraint.
    normal = df_all[(df_all["ignored_count"] == 0) & (df_all["min_answers"] == 0)]
    # 2) min_answers only (no ignore)
    min_answers_only = df_all[(df_all["ignored_count"] == 0)]
    # 3) ignore questions only (min_answers == 0)
    ignore_only = df_all[(df_all["min_answers"] == 0)]
    # 4) combination (any)
    combo = df_all

    best_normal = _pick_best(normal)
    best_min_answers = _pick_best(min_answers_only)
    best_ignore = _pick_best(ignore_only)
    best_combo = _pick_best(combo)

    def _fmt(row: pd.Series) -> str:
        ignored = row["ignored_questions"] if isinstance(row["ignored_questions"], str) else ""
        ignored = ignored if ignored else "(none)"
        return (
            f"kind={row['kind']} r={row['r']:.4f} p={row['p']:.4g} n={int(row['n'])} "
            f"min_answers={int(row['min_answers'])} ignored=[{ignored}]"
        )

    print("Correlation search saved:", out_path)
    print("Extended search saved:", out_path_extended)
    print("Top significant combos saved:", out_path_top_sig)
    print("Plots saved under:", plots_dir)
    print("Normal:", _fmt(best_normal))
    print("Min-answers:", _fmt(best_min_answers))
    print("Ignore-questions:", _fmt(best_ignore))
    print("Combo:", _fmt(best_combo))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
