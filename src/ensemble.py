"""Person 4: rank-fusion ensemble for Person 3 pattern model + GRU.
Run after training GRU: python -m src.ensemble
"""
import json, pickle
from pathlib import Path
from collections import Counter

from src.deep_learning import load_sessions, load_model, evaluate_model, DATA_DIR, MODEL_DIR, TOP_K
from src.pattern_recommender import load_recommender

BASE = Path(__file__).resolve().parent.parent

class RankFusionEnsemble:
    """Weighted Reciprocal Rank Fusion; robust to different score scales."""
    def __init__(self, pattern_model, gru_model, pattern_weight=0.5, gru_weight=0.5):
        self.pattern_model = pattern_model; self.gru_model = gru_model
        total = pattern_weight + gru_weight
        self.wp = pattern_weight / total; self.wg = gru_weight / total
    @staticmethod
    def _rrf(items, weight, constant=60):
        return {item: weight/(constant + rank) for rank, item in enumerate(items, 1)}
    def recommend(self, session_items, k=TOP_K):
        p = self.pattern_model.recommend(session_items, k=max(k*5, 50))
        g = self.gru_model.recommend(session_items, k=max(k*5, 50))
        scores = {}
        for source, weight in ((p, self.wp), (g, self.wg)):
            for item, score in self._rrf(source, weight).items():
                scores[item] = scores.get(item, 0.0) + score
        # Popularity fallback if either model has too few candidates.
        for item in getattr(self.pattern_model, 'popular_items', []):
            if len(scores) >= k: break
            scores.setdefault(item, 1e-9)
        return [item for item, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]]


def evaluate_ensemble(model, sessions, k=TOP_K):
    hits = 0; rr = 0.0; n = 0
    for session in sessions:
        if len(session) < 2: continue
        recs = model.recommend(session[:-1], k); target = session[-1]; n += 1
        if target in recs:
            hits += 1; rr += 1/(recs.index(target)+1)
    return {f'HitRate@{k}': hits/n if n else 0.0,
            f'Recall@{k}': hits/n if n else 0.0,
            f'MRR@{k}': rr/n if n else 0.0, 'n_cases': n}


def run():
    sessions = load_sessions()
    pattern = load_recommender(DATA_DIR)
    gru, meta = load_model(MODEL_DIR)
    # Tune only on validation; test is held back for final comparison.
    candidates = []
    for wp in (0.25, 0.5, 0.75):
        ensemble = RankFusionEnsemble(pattern, gru, wp, 1-wp)
        metrics = evaluate_ensemble(ensemble, sessions['val'])
        candidates.append({'pattern_weight': wp, 'gru_weight': 1-wp, **metrics})
    best = max(candidates, key=lambda x: x['MRR@10'])
    ensemble = RankFusionEnsemble(pattern, gru, best['pattern_weight'], best['gru_weight'])
    test_metrics = evaluate_ensemble(ensemble, sessions['test'])
    results = {'validation_trials': candidates, 'best_weights': best,
               'test_metrics': test_metrics}
    with open(DATA_DIR/'ensemble_results.json', 'w') as f: json.dump(results, f, indent=2)
    print('Ensemble test metrics:', test_metrics)
    return ensemble, results

if __name__ == '__main__': run()
