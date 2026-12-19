
"""
pattern_recommender.py - Person 3
---------------------------------
Recommendation Method based on Sequential Rules.

Features:
- Top-K recommendations for a session.
- Session Boost.
- Popularity and Recent Items baselines.
- Evaluation using HitRate@K, Recall@K and MRR@K.
- Hyperparameter tuning on validation.
- Final evaluation on test.
"""

import json
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

# Allow running directly or with python -m
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preprocessing import DEFAULT_OUTPUT, load_processed
from src.sequential_mining import build_rules, mine_patterns


# ========================= Settings =========================

K = 10
MAX_PATTERN_LEN = 3

GRID_MIN_SUPPORT = [0.0001, 0.00005, 0.00003]
GRID_SESSION_BOOST = [0.0]
BOOST_DECAY = 0.5


# ========================= Recommender =========================

class PatternRecommender:
    """
    Calculates recommendation scores using sequential rules
    and optional session boost.
    """

    def __init__(
        self,
        rules,
        popular_items,
        item2idx=None,
        exclude_seen=False,
        session_boost=0.0,
        boost_decay=BOOST_DECAY
    ):
        self.rules = rules
        self.popular_items = popular_items
        self.item2idx = item2idx or {}
        self.idx2item = {
            value: key for key, value in self.item2idx.items()
        }

        self.exclude_seen = exclude_seen
        self.session_boost = session_boost
        self.boost_decay = boost_decay

        self.max_ante = max(
            (len(antecedent) for antecedent in rules),
            default=1
        )

    def _scores(self, session_items):
        """Calculate scores for candidate next items."""

        scores = defaultdict(float)

        # Match the longest antecedents first
        for length in range(
            min(len(session_items), self.max_ante),
            0,
            -1
        ):
            antecedent = tuple(session_items[-length:])

            for item, confidence, support in self.rules.get(
                antecedent, ()
            ):
                scores[item] += confidence * length

        # Optional boost for items already seen in this session
        session_boost = getattr(self, "session_boost", 0.0)
        boost_decay = getattr(self, "boost_decay", BOOST_DECAY)
        if session_boost > 0:
            seen = set()

            for steps_back, item in enumerate(
                reversed(session_items)
            ):
                if item not in seen:
                    seen.add(item)

                    scores[item] += (
                        session_boost
                        * (boost_decay ** steps_back)
                    )

        return scores

    def recommend(self, session_items, k=K):
        """
        Return the top-k recommended encoded item IDs.
        """

        scores = self._scores(session_items)

        seen = (
            set(session_items)
            if self.exclude_seen
            else set()
        )

        ranked = [
            item
            for item, score in sorted(
                scores.items(),
                key=lambda x: x[1],
                reverse=True
            )
            if item not in seen
        ]

        result = ranked[:k]

        # Fill missing recommendations using popular items
        if len(result) < k:
            chosen = set(result) | seen

            for item in self.popular_items:
                if item not in chosen:
                    result.append(item)
                    chosen.add(item)

                    if len(result) == k:
                        break

        return result

    def recommend_with_scores(self, session_items, k=K):
        """
        Return (item_idx, score) pairs without popularity fallback.
        Useful for Ensemble.
        """

        scores = self._scores(session_items)

        return sorted(
            scores.items(),
            key=lambda x: x[1],
            reverse=True
        )[:k]

    def recommend_original(self, original_item_ids, k=K):
        """
        Accept original item IDs and return original item IDs.
        Unknown items are ignored.
        """

        session = [
            self.item2idx[item]
            for item in original_item_ids
            if item in self.item2idx
        ]

        recommendations = self.recommend(session, k)

        return [
            self.idx2item[item]
            for item in recommendations
            if item in self.idx2item
        ]


# ========================= Baselines =========================

class PopularityBaseline:
    def __init__(self, popular_items):
        self.popular_items = popular_items

    def recommend(self, session_items, k=K):
        seen = set(session_items)

        return [
            item
            for item in self.popular_items
            if item not in seen
        ][:k]


class RecentItemsBaseline:
    """Recommend most recent unique session items first, then popular items."""

    def __init__(self, popular_items):
        self.popular_items = popular_items

    def recommend(self, session_items, k=K):
        result = []
        seen = set()

        for item in reversed(session_items):
            if item not in seen:
                result.append(item)
                seen.add(item)

            if len(result) == k:
                return result

        for item in self.popular_items:
            if item not in seen:
                result.append(item)
                seen.add(item)

            if len(result) == k:
                break

        return result


# ========================= Evaluation =========================

def evaluate(model, sessions, k=K, mode="last"):
    """
    mode='last':
        Use all items except the last as input.
        Predict the last item.

    mode='all':
        Predict every item using its preceding items.
    """

    if mode not in ("last", "all"):
        raise ValueError("mode must be 'last' or 'all'")

    hits = 0
    rr_sum = 0.0
    n = 0

    for session in sessions:
        if len(session) < 2:
            continue

        if mode == "last":
            cases = [(session[:-1], session[-1])]
        else:
            cases = [
                (session[:i], session[i])
                for i in range(1, len(session))
            ]

        for prefix, target in cases:
            recommendations = model.recommend(prefix, k)
            n += 1

            if target in recommendations:
                hits += 1

                rank = recommendations.index(target) + 1
                rr_sum += 1.0 / rank

    hit_rate = hits / n if n else 0.0

    return {
        f"HitRate@{k}": hit_rate,
        f"Recall@{k}": hit_rate,
        f"MRR@{k}": rr_sum / n if n else 0.0,
        "n_cases": n
    }


# ========================= Build / Save / Load =========================

def popular_from_sessions(sessions):
    """Return items sorted by descending frequency."""

    return [
        item
        for item, _ in Counter(
            item
            for session in sessions
            for item in session
        ).most_common()
    ]


def build_model(
    train,
    item2idx,
    min_support_frac,
    exclude_seen=False,
    max_len=MAX_PATTERN_LEN,
    session_boost=0.0
):
    """Build one recommender using the given training sessions."""

    patterns, min_support = mine_patterns(
        train,
        min_support_frac,
        max_len
    )

    rules = build_rules(patterns)

    model = PatternRecommender(
        rules=rules,
        popular_items=popular_from_sessions(train),
        item2idx=item2idx,
        exclude_seen=exclude_seen,
        session_boost=session_boost,
        boost_decay=BOOST_DECAY
    )

    return model, len(patterns)


def save_recommender(model, folder=DEFAULT_OUTPUT):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    with open(folder / "pattern_recommender.pkl", "wb") as f:
        pickle.dump(model, f)


def load_recommender(folder=DEFAULT_OUTPUT):

    class ModelUnpickler(pickle.Unpickler):

        def find_class(self, module, name):

            if module == "__main__" and name == "PatternRecommender":
                return PatternRecommender

            return super().find_class(module, name)

    folder = Path(folder)

    model_path = folder / "pattern_recommender.pkl"

    with open(model_path, "rb") as f:
        return ModelUnpickler(f).load()


# ========================= Main =========================

def run_recommender(folder=DEFAULT_OUTPUT):
    """
    Tune parameters on validation.
    Evaluate the selected model and baselines on test.
    """

    sessions, item2idx = load_processed(folder)

    train = sessions["train"]
    val = sessions["val"]
    test = sessions["test"]

    if not train or not val or not test:
        raise ValueError(
            "Train, validation and test sessions must not be empty."
        )

    popular = popular_from_sessions(train)

    tuning = []
    best = None

    # Mine once per support value
    for frac in GRID_MIN_SUPPORT:

        patterns, min_support = mine_patterns(
            train,
            frac,
            MAX_PATTERN_LEN
        )

        rules = build_rules(patterns)

        for exclude_seen in (False, True):
            for boost in GRID_SESSION_BOOST:

                model = PatternRecommender(
                    rules=rules,
                    popular_items=popular,
                    item2idx=item2idx,
                    exclude_seen=exclude_seen,
                    session_boost=boost,
                    boost_decay=BOOST_DECAY
                )

                res = evaluate(model, val, K, "last")

                row = {
                    "min_support_frac": frac,
                    "min_support_sessions": min_support,
                    "exclude_seen": exclude_seen,
                    "session_boost": boost,
                    "n_patterns": len(patterns),
                    **res
                }

                tuning.append(row)

                print(
                    f"[val] minsup={frac} "
                    f"(={min_support} sessions) "
                    f"exclude_seen={exclude_seen} "
                    f"boost={boost} "
                    f"patterns={len(patterns)} "
                    f"Hit@{K}={res[f'HitRate@{K}']:.4f} "
                    f"MRR@{K}={res[f'MRR@{K}']:.4f}"
                )

                if (
                    best is None
                    or res[f"MRR@{K}"] > best[0]
                ):
                    best = (
                        res[f"MRR@{K}"],
                        frac,
                        exclude_seen,
                        boost,
                        model
                    )

    _, best_frac, best_exclude_seen, best_boost, best_model = best

    # Evaluate selected model on test
    results = {
        "best_params": {
            "min_support_frac": best_frac,
            "exclude_seen": best_exclude_seen,
            "session_boost": best_boost,
            "boost_decay": BOOST_DECAY,
            "max_pattern_len": MAX_PATTERN_LEN
        },

        "test_last_item": evaluate(
            best_model, test, K, "last"
        ),

        "test_all_positions": evaluate(
            best_model, test, K, "all"
        ),

        "baselines_test_last_item": {
    "popularity": evaluate(
        PopularityBaseline(popular),
        test,
        K,
        "last"
    )
},

        "tuning_on_validation": tuning
    }

    save_recommender(best_model, folder)

    folder = Path(folder)

    with open(
        folder / "pattern_model_results.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(results, f, indent=2)

    return best_model, results


# ========================= Printing Results =========================


def _print_block(title, res):
    print(f"\n{title}:")

    for metric, value in res.items():
        if isinstance(value, float):
            print(f"  {metric:20}: {value:.4f}")
        else:
            print(f"  {metric:20}: {value}")


if __name__ == "__main__":
    _, results = run_recommender()

    print("\nBest params:", results["best_params"])

    _print_block("test_last_item", results["test_last_item"])
    _print_block("test_all_positions", results["test_all_positions"])
    _print_block(
        "baseline: popularity",
        results["baselines_test_last_item"]["popularity"]
    )


    
