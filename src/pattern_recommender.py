"""
pattern_recommender.py - Person 3
---------------------------------
Recommendation Method مبني على الـ Sequential Rules من sequential_mining.py

  - recommend(session)  -> Top 10 items لـ Session واحدة
  - evaluate(...)       -> Hit Rate@10 و Recall@10 و MRR@10
  - run_recommender()   -> يجرّب إعدادات على الـ validation، يختار الأفضل، يقيّمه على الـ test ويحفظه

الاستخدام:
    python -m src.pattern_recommender

للأعضاء التانيين (Person 4 و 5):
    from src.pattern_recommender import load_recommender
    model = load_recommender()
    model.recommend_original([214536502, 214536500], k=10)   # بالـ item_id الأصلي
"""

import json
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preprocessing import DEFAULT_OUTPUT, load_processed
from src.sequential_mining import build_rules, mine_patterns

K = 10

# إعدادات بنجرّبها على الـ validation
GRID_MIN_SUPPORT = [0.0005, 0.0002, 0.0001]
GRID_EXCLUDE_SEEN = [False, True]
MAX_PATTERN_LEN = 3


# ========================= Recommender =========================

class PatternRecommender:
    """
    بيدوّر على rules الـ antecedent بتاعها = آخر L items في الـ session (L من الأطول للأقصر)،
    ويجمّع score لكل next-item:  score += confidence * L   (التطابق الأطول وزنه أكبر).
    لو النتائج أقل من k، بيكمّل بأشهر items (fallback).
    """

    def __init__(self, rules, popular_items, item2idx=None, exclude_seen=False):
        self.rules = rules
        self.popular_items = popular_items          # قائمة items (مشفرة) من الأشهر للأقل
        self.item2idx = item2idx or {}
        self.idx2item = {v: k for k, v in self.item2idx.items()}
        self.exclude_seen = exclude_seen
        self.max_ante = max((len(a) for a in rules), default=1)

    def recommend(self, session_items, k=K):
        """session_items: قائمة items مشفرة (item_idx) بالترتيب. بترجّع قائمة k items مشفرة."""
        scores = defaultdict(float)
        for length in range(min(len(session_items), self.max_ante), 0, -1):
            antecedent = tuple(session_items[-length:])
            for item, confidence, _support in self.rules.get(antecedent, ()):
                scores[item] += confidence * length

        seen = set(session_items) if self.exclude_seen else set()
        ranked = [i for i, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)
                  if i not in seen]
        result = ranked[:k]

        if len(result) < k:                                   # fallback: الأشهر
            chosen = set(result) | seen
            for item in self.popular_items:
                if item not in chosen:
                    result.append(item)
                    chosen.add(item)
                    if len(result) == k:
                        break
        return result

    def recommend_original(self, original_item_ids, k=K):
        """نفس recommend لكن بالـ item_id الأصلي (للـ Streamlit). الـ items الغريبة بتتتجاهل."""
        session = [self.item2idx[i] for i in original_item_ids if i in self.item2idx]
        return [self.idx2item[i] for i in self.recommend(session, k)]


# ========================= Evaluation =========================

def evaluate(model, sessions, k=K, mode="last"):
    """
    mode="last": الـ input = كل الـ session ما عدا آخر item، والـ target = آخر item.
    mode="all" : كل حدث في الـ session بيتوقع اللي بعده (عينات أكتر).
    بنرجّع Hit Rate@k و Recall@k و MRR@k.
    (Recall@k = Hit Rate@k هنا لأن فيه target واحد بس لكل توقع.)
    """
    hits, rr_sum, n = 0, 0.0, 0
    for session in sessions:
        if len(session) < 2:
            continue
        cases = [(session[:-1], session[-1])] if mode == "last" else \
                [(session[:i], session[i]) for i in range(1, len(session))]
        for prefix, target in cases:
            recs = model.recommend(prefix, k)
            n += 1
            if target in recs:
                hits += 1
                rr_sum += 1.0 / (recs.index(target) + 1)

    hit = hits / n if n else 0.0
    return {f"HitRate@{k}": hit, f"Recall@{k}": hit, f"MRR@{k}": rr_sum / n if n else 0.0, "n_cases": n}


# ========================= Build / Save / Load =========================

def popular_from_sessions(sessions):
    return [item for item, _ in Counter(i for s in sessions for i in s).most_common()]


def build_model(train, item2idx, min_support_frac, exclude_seen, max_len=MAX_PATTERN_LEN):
    patterns, _ = mine_patterns(train, min_support_frac, max_len)
    rules = build_rules(patterns)
    return PatternRecommender(rules, popular_from_sessions(train), item2idx, exclude_seen), len(patterns)


def save_recommender(model, folder=DEFAULT_OUTPUT):
    with open(Path(folder) / "pattern_recommender.pkl", "wb") as f:
        pickle.dump(model, f)


def load_recommender(folder=DEFAULT_OUTPUT):
    with open(Path(folder) / "pattern_recommender.pkl", "rb") as f:
        return pickle.load(f)


# ========================= Main =========================

def run_recommender(folder=DEFAULT_OUTPUT):
    sessions, item2idx = load_processed(folder)
    train, val, test = sessions["train"], sessions["val"], sessions["test"]

    # 1) جرّب الإعدادات على الـ validation
    tuning, best = [], None
    for frac in GRID_MIN_SUPPORT:
        for exclude in GRID_EXCLUDE_SEEN:
            model, n_patterns = build_model(train, item2idx, frac, exclude)
            res = evaluate(model, val, K, "last")
            row = {"min_support_frac": frac, "exclude_seen": exclude, "n_patterns": n_patterns, **res}
            tuning.append(row)
            print(f"[val] minsup={frac} exclude_seen={exclude} patterns={n_patterns} "
                  f"Hit@{K}={res[f'HitRate@{K}']:.4f} MRR@{K}={res[f'MRR@{K}']:.4f}")
            if best is None or res[f"MRR@{K}"] > best[0]:
                best = (res[f"MRR@{K}"], frac, exclude, model)

    _, best_frac, best_exclude, best_model = best

    # 2) قيّم الأفضل على الـ test (مرة واحدة)
    results = {
        "best_params": {"min_support_frac": best_frac, "exclude_seen": best_exclude,
                        "max_pattern_len": MAX_PATTERN_LEN},
        "test_last_item": evaluate(best_model, test, K, "last"),
        "test_all_positions": evaluate(best_model, test, K, "all"),
        "tuning_on_validation": tuning,
    }
    save_recommender(best_model, folder)
    with open(Path(folder) / "pattern_model_results.json", "w") as f:
        json.dump(results, f, indent=2)
    return best_model, results


if __name__ == "__main__":
    # بنستورد من الموديول نفسه عشان الـ pickle يتحفظ باسم src.pattern_recommender
    # (لو اتحفظ باسم __main__ محدش تاني هيعرف يحمّله)
    from src.pattern_recommender import run_recommender

    _, res = run_recommender()
    print("\nBest params:", res["best_params"])
    for key in ("test_last_item", "test_all_positions"):
        print(f"\n{key}:")
        for metric, value in res[key].items():
            print(f"  {metric:12}: {value:.4f}" if isinstance(value, float) else f"  {metric:12}: {value}")