"""
sequential_mining.py - Person 3
-------------------------------
Sequential Pattern Mining باستخدام PrefixSpan على sessions الـ train فقط.

الخطوات:
  1. تحميل sessions الـ train (قوائم items مشفرة) من preprocessing.
  2. PrefixSpan يطلّع Frequent Sequential Patterns.
  3. نحوّل الـ Patterns لـ Sequential Rules:  (a, b) -> c  بـ confidence و support.
  4. نحفظ الـ patterns والـ rules (pickle) + ملف CSV مقروء للتقرير.

الاستخدام:
    python -m src.sequential_mining
"""

import pickle
<<<<<<< Updated upstream
=======
import sys
>>>>>>> Stashed changes
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd
from prefixspan import PrefixSpan

<<<<<<< Updated upstream
from src.preprocessing import DEFAULT_OUTPUT, load_processed

# ========================= Settings =========================
MIN_SUPPORT_FRAC = 0.0005   # الـ pattern لازم يظهر في 0.05% من الـ sessions (حوالي 40 session)
=======
# يخلّي الملف يشتغل حتى لو اتشغّل مباشرة (زرار Run) مش بـ python -m
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preprocessing import DEFAULT_OUTPUT, load_processed

# ========================= Settings =========================
MIN_SUPPORT_FRAC = 0.00003   # الحد الأدنى فعلياً session 2 (أحسن قيمة طلعت على الـ validation)
>>>>>>> Stashed changes
MAX_PATTERN_LEN = 3         # أقصى طول للـ pattern (أكبر من كده بطيء جدًا ومش بيفيد كتير)
TOP_K_PER_RULE = 20         # أقصى عدد next-items محفوظين لكل antecedent


# ========================= Mining =========================

def mine_patterns(sessions, min_support_frac=MIN_SUPPORT_FRAC, max_len=MAX_PATTERN_LEN,
                  max_sessions=None):
    """
    PrefixSpan على قائمة sessions.
    بيرجّع list من (support, pattern) حيث support = عدد الـ sessions اللي فيها الـ pattern.
    max_sessions: لو الداتا كبيرة وعايز تجرب بسرعة، خد sample من الـ sessions.
    """
    if max_sessions and len(sessions) > max_sessions:
        sessions = sessions[:max_sessions]  # أقدم sessions (مش random عشان نحافظ على الترتيب الزمني)

    min_support = max(2, int(len(sessions) * min_support_frac))
    ps = PrefixSpan(sessions)
    ps.maxlen = max_len
    patterns = ps.frequent(min_support)
    return patterns, min_support


# ========================= Rules =========================

def build_rules(patterns, top_k=TOP_K_PER_RULE):
    """
    كل pattern طوله >= 2 بيتحوّل لـ rule:
        antecedent = pattern[:-1]   ->   consequent = pattern[-1]
        confidence = support(pattern) / support(antecedent)
    بنرجّع dict:  antecedent (tuple) -> [(next_item, confidence, support), ...] مرتبة من الأفضل.
    """
    support_of = {tuple(p): s for s, p in patterns}
    rules = defaultdict(list)

    for support, pattern in patterns:
        if len(pattern) < 2:
            continue
        antecedent, consequent = tuple(pattern[:-1]), pattern[-1]
        ante_support = support_of.get(antecedent)
        if not ante_support:
            continue
        rules[antecedent].append((consequent, support / ante_support, support))

    return {
        ante: sorted(items, key=lambda r: (r[1], r[2]), reverse=True)[:top_k]
        for ante, items in rules.items()
    }


# ========================= Save / Load =========================

def save_mining_results(patterns, rules, idx2item, output_dir=DEFAULT_OUTPUT):
    output_dir = Path(output_dir)
    with open(output_dir / "patterns.pkl", "wb") as f:
        pickle.dump(patterns, f)
    with open(output_dir / "rules.pkl", "wb") as f:
        pickle.dump(rules, f)

    # CSV مقروء بالـ item_id الأصلي (للتقرير و Person 5)
    rows = [
        {"length": len(p), "support": s,
         "pattern": " -> ".join(str(idx2item.get(i, i)) for i in p)}
        for s, p in patterns if len(p) >= 2
    ]
    table = pd.DataFrame(rows)
    if not table.empty:
        table = table.sort_values(["length", "support"], ascending=[True, False])
    table.to_csv(output_dir / "frequent_patterns.csv", index=False)
    return table


def load_mining_results(folder=DEFAULT_OUTPUT):
    folder = Path(folder)
    with open(folder / "patterns.pkl", "rb") as f:
        patterns = pickle.load(f)
    with open(folder / "rules.pkl", "rb") as f:
        rules = pickle.load(f)
    return patterns, rules


# ========================= Main =========================

def run_mining(folder=DEFAULT_OUTPUT, min_support_frac=MIN_SUPPORT_FRAC,
               max_len=MAX_PATTERN_LEN, max_sessions=None):
    sessions, item2idx = load_processed(folder)
    idx2item = {v: k for k, v in item2idx.items()}
    train = sessions["train"]

    start = time.time()
    patterns, min_support = mine_patterns(train, min_support_frac, max_len, max_sessions)
    rules = build_rules(patterns)
    table = save_mining_results(patterns, rules, idx2item, folder)

    by_len = pd.Series([len(p) for _, p in patterns]).value_counts().sort_index()
    info = {
        "train_sessions_used": min(len(train), max_sessions or len(train)),
        "min_support (sessions)": min_support,
        "max_pattern_len": max_len,
        "total_patterns": len(patterns),
        **{f"patterns_len_{k}": int(v) for k, v in by_len.items()},
        "antecedents_with_rules": len(rules),
        "seconds": round(time.time() - start, 1),
    }
    return patterns, rules, table, info


if __name__ == "__main__":
    _, _, tbl, info = run_mining()
    print("Sequential mining done!")
    for key, value in info.items():
        print(f"{key:26}: {value}")
    print("\nTop 10 patterns:")
    print(tbl.sort_values("support", ascending=False).head(10).to_string(index=False))