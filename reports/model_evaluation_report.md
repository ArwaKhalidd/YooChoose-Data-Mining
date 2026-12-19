# Model Evaluation & Comparison Report

Evaluated on held-out test set (`last`-item next-item prediction, K=10).

| Model | HitRate@10 | Recall@10 | MRR@10 | Cases | Time (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rank-Fusion Ensemble | 0.5832 | 0.5832 | 0.3612 | 17213 | 13.57 |
| Pattern Recommender (PrefixSpan) | 0.5675 | 0.5675 | 0.3572 | 17213 | 0.23 |
| GRU (Deep Learning) | 0.5637 | 0.5637 | 0.3479 | 17213 | 12.33 |
| Recent Items Baseline | 0.3823 | 0.3823 | 0.3114 | 17213 | 0.05 |
| Popularity Baseline | 0.0296 | 0.0296 | 0.0090 | 17213 | 7.39 |

## Best Model
- **Rank-Fusion Ensemble** (MRR@10 = 0.3612, Recall@10 = 0.5832)

## Key Findings
- Best overall model on test MRR@10: Rank-Fusion Ensemble (MRR@10=0.3612, Recall@10=0.5832).
- Deep Learning vs Sequential Pattern Mining: Pattern Recommender leads by 0.0094 in MRR@10.
- Ensemble weights selected on validation: pattern=0.50, gru=0.50 (test MRR@10=0.3612).
- Pattern Recommender vs Popularity Baseline: +0.3482 MRR@10 (confirms mined sequential rules contribute beyond popularity fallback).
- Sequential rule coverage on test sessions: 16617/17213 (96.5%) matched >= 1 mined PrefixSpan rule.

## Limitations
- Cold-start / unseen items: validation and test sessions drop items absent from training.
- Sequence truncation: GRU only attends to the most recent 20 items.
- PrefixSpan scalability: sequential rules are capped at max length 3 to keep mining tractable.
- Rank-only fusion: Reciprocal Rank Fusion ignores raw confidence/logit magnitudes across models.
- Implicit click feedback only: buys/price/dwell-time signals are not fed into the next-item ranker.
