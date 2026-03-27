import json
import re
from collections import Counter
from dataclasses import dataclass, asdict
from typing import List, Tuple, Dict, Any

import pandas as pd
from bs4 import BeautifulSoup


# -----------------------------
# Utils
# -----------------------------
def normalize_html(html: str) -> str:
    """Normalize HTML string for normalized exact match."""
    if html is None:
        return ""
    html = html.strip()
    html = re.sub(r"\s+", " ", html)
    return html


def is_valid_html_fragment(html: str) -> bool:
    """
    Check whether an HTML fragment can be parsed.
    For fragment-level tasks (node completion), wrap with a container.
    """
    try:
        wrapped = f"<div id='__root__'>{html}</div>"
        soup = BeautifulSoup(wrapped, "lxml")
        return soup is not None
    except Exception:
        return False


def is_valid_html_document(html: str) -> bool:
    """
    Check whether a full HTML document can be parsed.
    """
    try:
        soup = BeautifulSoup(html, "lxml")
        return soup is not None
    except Exception:
        return False


# -----------------------------
# Tree extraction
# -----------------------------
def parse_html_fragment(html: str):
    wrapped = f"<div id='__root__'>{html}</div>"
    soup = BeautifulSoup(wrapped, "lxml")
    root = soup.find(id="__root__")
    return root


def parse_html_document(html: str):
    soup = BeautifulSoup(html, "lxml")
    return soup


def get_class_tokens(node) -> Tuple[str, ...]:
    cls = node.get("class", [])
    if not cls:
        return tuple()
    return tuple(sorted(cls))


def extract_tree_signatures_from_fragment(html: str) -> List[Tuple[str, int, Tuple[str, ...]]]:
    """
    Extract node signatures as (tag, depth, class_tokens).
    Depth starts from children under artificial root.
    """
    root = parse_html_fragment(html)
    sigs = []

    def dfs(node, depth: int):
        for child in getattr(node, "children", []):
            if getattr(child, "name", None) is not None:
                sigs.append((child.name, depth, get_class_tokens(child)))
                dfs(child, depth + 1)

    dfs(root, 0)
    return sigs


def extract_tree_signatures_from_document(html: str) -> List[Tuple[str, int, Tuple[str, ...]]]:
    soup = parse_html_document(html)
    sigs = []

    html_tag = soup.find("html")
    if html_tag is None:
        return sigs

    def dfs(node, depth: int):
        for child in getattr(node, "children", []):
            if getattr(child, "name", None) is not None:
                sigs.append((child.name, depth, get_class_tokens(child)))
                dfs(child, depth + 1)

    sigs.append((html_tag.name, 0, get_class_tokens(html_tag)))
    dfs(html_tag, 1)
    return sigs


def node_f1(pred_sigs: List[Tuple[str, int, Tuple[str, ...]]],
            gt_sigs: List[Tuple[str, int, Tuple[str, ...]]]) -> Dict[str, float]:
    """
    Multiset F1 over node signatures.
    """
    pred_counter = Counter(pred_sigs)
    gt_counter = Counter(gt_sigs)

    overlap = sum((pred_counter & gt_counter).values())
    pred_total = sum(pred_counter.values())
    gt_total = sum(gt_counter.values())

    precision = overlap / pred_total if pred_total > 0 else 0.0
    recall = overlap / gt_total if gt_total > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall > 0 else 0.0)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


# -----------------------------
# Optional tree edit distance
# -----------------------------
def extract_tag_depth_sequence_from_fragment(html: str) -> List[Tuple[str, int]]:
    sigs = extract_tree_signatures_from_fragment(html)
    return [(tag, depth) for tag, depth, _ in sigs]


def extract_tag_depth_sequence_from_document(html: str) -> List[Tuple[str, int]]:
    sigs = extract_tree_signatures_from_document(html)
    return [(tag, depth) for tag, depth, _ in sigs]


def levenshtein(seq1: List[Any], seq2: List[Any]) -> int:
    n, m = len(seq1), len(seq2)
    dp = [[0] * (m + 1) for _ in range(n + 1)]

    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if seq1[i - 1] == seq2[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost
            )
    return dp[n][m]


def tree_similarity_from_sequences(pred_seq: List[Any], gt_seq: List[Any]) -> float:
    dist = levenshtein(pred_seq, gt_seq)
    denom = max(len(pred_seq), len(gt_seq), 1)
    return 1.0 - dist / denom


# -----------------------------
# Metric computation
# -----------------------------
@dataclass
class EvalResult:
    raw_em: float
    norm_em: float
    syntax_valid: float
    node_precision: float
    node_recall: float
    node_f1: float
    tree_similarity: float


def evaluate_pair(pred_html: str, gt_html: str, mode: str = "fragment") -> EvalResult:
    """
    mode: 'fragment' or 'document'
    """
    pred_html = pred_html or ""
    gt_html = gt_html or ""

    raw_em = float(pred_html == gt_html)
    norm_em = float(normalize_html(pred_html) == normalize_html(gt_html))

    if mode == "fragment":
        syntax_valid = float(is_valid_html_fragment(pred_html))
        try:
            pred_sigs = extract_tree_signatures_from_fragment(pred_html)
        except Exception:
            pred_sigs = []
        try:
            gt_sigs = extract_tree_signatures_from_fragment(gt_html)
        except Exception:
            gt_sigs = []

        try:
            pred_seq = extract_tag_depth_sequence_from_fragment(pred_html)
        except Exception:
            pred_seq = []
        try:
            gt_seq = extract_tag_depth_sequence_from_fragment(gt_html)
        except Exception:
            gt_seq = []

    elif mode == "document":
        syntax_valid = float(is_valid_html_document(pred_html))
        try:
            pred_sigs = extract_tree_signatures_from_document(pred_html)
        except Exception:
            pred_sigs = []
        try:
            gt_sigs = extract_tree_signatures_from_document(gt_html)
        except Exception:
            gt_sigs = []

        try:
            pred_seq = extract_tag_depth_sequence_from_document(pred_html)
        except Exception:
            pred_seq = []
        try:
            gt_seq = extract_tag_depth_sequence_from_document(gt_html)
        except Exception:
            gt_seq = []
    else:
        raise ValueError("mode must be 'fragment' or 'document'")

    f1_dict = node_f1(pred_sigs, gt_sigs)
    tree_sim = tree_similarity_from_sequences(pred_seq, gt_seq)

    return EvalResult(
        raw_em=raw_em,
        norm_em=norm_em,
        syntax_valid=syntax_valid,
        node_precision=f1_dict["precision"],
        node_recall=f1_dict["recall"],
        node_f1=f1_dict["f1"],
        tree_similarity=tree_sim,
    )


# -----------------------------
# Dataset-level evaluation
# -----------------------------
def load_jsonl(path: str) -> List[Dict[str, Any]]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def evaluate_records(records: List[Dict[str, Any]],
                     pred_key: str,
                     gt_key: str,
                     mode: str) -> pd.DataFrame:
    rows = []
    for rec in records:
        result = evaluate_pair(rec.get(pred_key, ""), rec.get(gt_key, ""), mode=mode)
        row = {"id": rec.get("id", "")}
        row.update(asdict(result))
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_df(df: pd.DataFrame) -> Dict[str, float]:
    metric_cols = [c for c in df.columns if c != "id"]
    return {c: float(df[c].mean()) for c in metric_cols}


if __name__ == "__main__":
    # Example:
    # python eval_html.py test_predictions.jsonl

    import sys

    input_path = sys.argv[1]
    records = load_jsonl(input_path)

    # Stage1: scaffold, usually treat as document if it includes html/body
    stage1_base_df = evaluate_records(records, "stage1_pred_base", "stage1_gt", mode="document")
    stage1_lora_df = evaluate_records(records, "stage1_pred_lora", "stage1_gt", mode="document")

    # Stage2: target node, usually fragment
    stage2_base_df = evaluate_records(records, "stage2_pred_base", "stage2_gt", mode="fragment")
    stage2_lora_df = evaluate_records(records, "stage2_pred_lora", "stage2_gt", mode="fragment")

    summary = pd.DataFrame([
        {"model": "base", "stage": "stage1", **summarize_df(stage1_base_df)},
        {"model": "lora", "stage": "stage1", **summarize_df(stage1_lora_df)},
        {"model": "base", "stage": "stage2", **summarize_df(stage2_base_df)},
        {"model": "lora", "stage": "stage2", **summarize_df(stage2_lora_df)},
    ])

    print(summary.to_string(index=False))