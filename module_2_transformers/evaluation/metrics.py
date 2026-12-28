"""Evaluation metric utilities for Module 2 transformers."""

from collections import Counter
import math
from typing import Dict, List


def token_f1(prediction: str, reference: str) -> float:
    pred_toks = prediction.lower().split()
    ref_toks = reference.lower().split()
    if not pred_toks or not ref_toks:
        return 0.0
    common = sum((Counter(pred_toks) & Counter(ref_toks)).values())
    if common == 0:
        return 0.0
    prec = common / len(pred_toks)
    rec = common / len(ref_toks)
    return 2 * prec * rec / (prec + rec)


def rouge_l_f1(prediction: str, reference: str) -> float:
    a = prediction.lower().split()
    b = reference.lower().split()
    if not a or not b:
        return 0.0
    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if a[i - 1] == b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    lcs = dp[m][n]
    if lcs == 0:
        return 0.0
    prec = lcs / m
    rec = lcs / n
    return 2 * prec * rec / (prec + rec)


def safe_perplexity(loss_value: float) -> float:
    return round(math.exp(min(loss_value, 20.0)), 3)


def summarize_generation_metrics(pairs: List[Dict[str, str]]) -> Dict[str, float]:
    if not pairs:
        return {"avg_token_f1": 0.0, "avg_rouge_l": 0.0}
    f1s = [token_f1(p["prediction"], p["reference"]) for p in pairs]
    rls = [rouge_l_f1(p["prediction"], p["reference"]) for p in pairs]
    return {
        "avg_token_f1": round(sum(f1s) / len(f1s), 4),
        "avg_rouge_l": round(sum(rls) / len(rls), 4),
    }
