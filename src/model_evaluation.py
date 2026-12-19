"""Person 4: Unified model evaluation, comparison, and limitations analysis.

Compares:
- PopularityBaseline
- RecentItemsBaseline
- PatternRecommender (Person 3: Sequential Pattern Mining)
- GRURecommender (Person 4: Deep Learning)
- RankFusionEnsemble (Person 4: Ensemble of Pattern + GRU)

Run:
    python -m src.model_evaluation
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from src.deep_learning import DATA_DIR, MODEL_DIR, TOP_K, load_model, load_sessions
from src.ensemble import RankFusionEnsemble
from src.pattern_recommender import (
    PopularityBaseline,
    RecentItemsBaseline,
    evaluate,
    load_recommender,
    popular_from_sessions,
)

BASE = Path(__file__).resolve().parent.parent
REPORT_DIR = BASE / "reports"


def evaluate_with_timing(name, model, sessions, k=TOP_K, mode="last"):
    """Evaluate a recommender and record runtime on the supplied split."""
    start = time.time()
    metrics = evaluate(model, sessions, k=k, mode=mode)
    metrics["eval_seconds"] = round(time.time() - start, 2)
    return {"model": name, **metrics}


def _load_best_ensemble_weights(result_path=DATA_DIR / "ensemble_results.json"):
    if result_path.is_file():
        with open(result_path, encoding="utf-8") as f:
            data = json.load(f)
        best = data.get("best_weights", {})
        return float(best.get("pattern_weight", 0.5)), float(best.get("gru_weight", 0.5))
    return 0.5, 0.5


def analyze_limitations(rows, gru_meta, wp, wg):
    """Return concrete, data-backed observations and limitations."""
    by_name = {r["model"]: r for r in rows}
    best_row = max(rows, key=lambda r: r[f"MRR@{TOP_K}"])
    observations = [
        f"Best overall model on test MRR@{TOP_K}: {best_row['model']} "
        f"(MRR@{TOP_K}={best_row[f'MRR@{TOP_K}']:.4f}, Recall@{TOP_K}={best_row[f'Recall@{TOP_K}']:.4f})."
    ]
    if "GRU (Deep Learning)" in by_name and "Pattern Recommender (PrefixSpan)" in by_name:
        gru_mrr = by_name["GRU (Deep Learning)"][f"MRR@{TOP_K}"]
        pat_mrr = by_name["Pattern Recommender (PrefixSpan)"][f"MRR@{TOP_K}"]
        diff = gru_mrr - pat_mrr
        better = "GRU" if diff >= 0 else "Pattern Recommender"
        observations.append(
            f"Deep Learning vs Sequential Pattern Mining: {better} leads by "
            f"{abs(diff):.4f} in MRR@{TOP_K}."
        )
    if "Rank-Fusion Ensemble" in by_name:
        ens_mrr = by_name["Rank-Fusion Ensemble"][f"MRR@{TOP_K}"]
        observations.append(
            f"Ensemble weights selected on validation: pattern={wp:.2f}, gru={wg:.2f} "
            f"(test MRR@{TOP_K}={ens_mrr:.4f})."
        )
    if "Popularity Baseline" in by_name and "Pattern Recommender (PrefixSpan)" in by_name:
        pat_mrr = by_name["Pattern Recommender (PrefixSpan)"][f"MRR@{TOP_K}"]
        pop_mrr = by_name["Popularity Baseline"][f"MRR@{TOP_K}"]
        observations.append(
            f"Pattern Recommender vs Popularity Baseline: +{pat_mrr - pop_mrr:.4f} MRR@{TOP_K} "
            "(confirms mined sequential rules contribute beyond popularity fallback)."
        )

    limitations = [
        "Cold-start / unseen items: validation and test sessions drop items absent from training.",
        f"Sequence truncation: GRU only attends to the most recent {gru_meta.get('max_seq_len', 20)} items.",
        "PrefixSpan scalability: sequential rules are capped at max length 3 to keep mining tractable.",
        "Rank-only fusion: Reciprocal Rank Fusion ignores raw confidence/logit magnitudes across models.",
        "Implicit click feedback only: buys/price/dwell-time signals are not fed into the next-item ranker.",
    ]
    return observations, limitations


def write_markdown_report(summary, output_path=REPORT_DIR / "model_evaluation_report.md"):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Model Evaluation & Comparison Report",
        "",
        f"Evaluated on held-out test set (`last`-item next-item prediction, K={TOP_K}).",
        "",
        "| Model | HitRate@10 | Recall@10 | MRR@10 | Cases | Time (s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary["comparison"]:
        lines.append(
            f"| {row['model']} | {row['HitRate@10']:.4f} | {row['Recall@10']:.4f} | "
            f"{row['MRR@10']:.4f} | {row['n_cases']} | {row['eval_seconds']:.2f} |"
        )
    lines.extend(["", "## Best Model", f"- **{summary['best_model']['model']}** (MRR@10 = {summary['best_model']['MRR@10']:.4f}, Recall@10 = {summary['best_model']['Recall@10']:.4f})"])
    lines.extend(["", "## Key Findings"])
    lines.extend(f"- {item}" for item in summary["observations"])
    lines.extend(["", "## Limitations"])
    lines.extend(f"- {item}" for item in summary["limitations"])
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(output_path)


def run():
    sessions = load_sessions()
    train, test = sessions["train"], sessions["test"]

    popular = popular_from_sessions(train)
    pop_model = PopularityBaseline(popular)
    recent_model = RecentItemsBaseline(popular)
    pattern_model = load_recommender(DATA_DIR)
    gru_model, gru_meta = load_model(MODEL_DIR)
    wp, wg = _load_best_ensemble_weights()
    ensemble_model = RankFusionEnsemble(pattern_model, gru_model, pattern_weight=wp, gru_weight=wg)

    models = [
        ("Popularity Baseline", pop_model),
        ("Recent Items Baseline", recent_model),
        ("Pattern Recommender (PrefixSpan)", pattern_model),
        ("GRU (Deep Learning)", gru_model),
        ("Rank-Fusion Ensemble", ensemble_model),
    ]

    rows = [evaluate_with_timing(name, model, test, k=TOP_K, mode="last") for name, model in models]
    rows_sorted = sorted(rows, key=lambda r: r[f"MRR@{TOP_K}"], reverse=True)
    observations, limitations = analyze_limitations(rows_sorted, gru_meta, wp, wg)

    # Verify Person 3 sequential rules actually fire on test prefixes (not pure popularity fallback)
    test_prefixes = [s[:-1] for s in test if len(s) >= 2]
    matched = sum(1 for p in test_prefixes if pattern_model.recommend_with_scores(p, k=1))
    rule_coverage = matched / len(test_prefixes) if test_prefixes else 0.0
    observations.append(
        f"Sequential rule coverage on test sessions: {matched}/{len(test_prefixes)} "
        f"({rule_coverage * 100:.1f}%) matched >= 1 mined PrefixSpan rule."
    )

    summary = {
        "k": TOP_K,
        "best_model": rows_sorted[0],
        "comparison": rows_sorted,
        "ensemble_weights": {"pattern_weight": wp, "gru_weight": wg},
        "pattern_rule_coverage": round(rule_coverage, 4),
        "observations": observations,
        "limitations": limitations,
    }

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(DATA_DIR / "model_comparison.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    report_path = write_markdown_report(summary)

    print("\n=== Model Evaluation Comparison (Test Set) ===")
    for r in rows_sorted:
        print(
            f"{r['model']:34} | Hit@{TOP_K}={r[f'HitRate@{TOP_K}']:.4f} | "
            f"Recall@{TOP_K}={r[f'Recall@{TOP_K}']:.4f} | MRR@{TOP_K}={r[f'MRR@{TOP_K}']:.4f} "
            f"({r['eval_seconds']:.2f}s)"
        )
    print(f"\nBest Model: {rows_sorted[0]['model']}")
    print(f"Saved JSON -> {DATA_DIR / 'model_comparison.json'}")
    print(f"Saved Report -> {report_path}")
    return summary


if __name__ == "__main__":
    run()
