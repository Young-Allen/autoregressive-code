import os
import glob
import json
from typing import List, Optional, Tuple

import pandas as pd
from bs4 import BeautifulSoup, Tag
from tqdm import tqdm


# =========================
# Config
# =========================

DATASET_ROOT = "/mnt/d/datasets/WebSight/v0.2_split/train"
OUTPUT_DIR = "../sft_data/raw_data"
OUTPUT_PATH = os.path.join(OUTPUT_DIR, "stage1_scaffold_train.jsonl")

INSTRUCTION_TEMPLATE = (
    "You are a professional frontend code generation expert. "
    "Generate the webpage scaffold structure based on the user's description, "
    "including both the scaffold node list and the corresponding scaffold HTML."
)


# =========================
# DOM helpers
# =========================

def is_element(node) -> bool:
    return isinstance(node, Tag)


def get_element_children(node: Tag) -> List[Tag]:
    return [c for c in node.children if is_element(c)]


def get_attr_str(tag: Tag, attr_name: str) -> Optional[str]:
    value = tag.get(attr_name, None)
    if value is None:
        return None
    if attr_name == "class" and isinstance(value, list):
        value = " ".join(value).strip()
    else:
        value = str(value).strip()
    return value if value else None


def render_open_tag_with_attrs(tag: Tag, indent: int = 0) -> str:
    pad = "  " * indent
    attrs = []

    class_attr = get_attr_str(tag, "class")
    style_attr = get_attr_str(tag, "style")

    if class_attr:
        attrs.append(f'class="{class_attr}"')
    if style_attr:
        attrs.append(f'style="{style_attr}"')

    if attrs:
        return f"{pad}<{tag.name} {' '.join(attrs)}>"
    return f"{pad}<{tag.name}>"


def render_close_tag(tag_name: str, indent: int = 0) -> str:
    pad = "  " * indent
    return f"{pad}</{tag_name}>"


def render_empty_tag_with_attrs(tag: Tag, indent: int = 0) -> str:
    pad = "  " * indent
    attrs = []

    class_attr = get_attr_str(tag, "class")
    style_attr = get_attr_str(tag, "style")

    if class_attr:
        attrs.append(f'class="{class_attr}"')
    if style_attr:
        attrs.append(f'style="{style_attr}"')

    if attrs:
        return f"{pad}<{tag.name} {' '.join(attrs)}></{tag.name}>"
    return f"{pad}<{tag.name}></{tag.name}>"


def extract_stylesheet_links(soup: BeautifulSoup) -> List[str]:
    link_strs = []
    seen = set()

    for link in soup.find_all("link"):
        rel = link.get("rel", [])
        href = link.get("href", None)

        if not href:
            continue

        rel_values = rel if isinstance(rel, list) else [rel]
        rel_values = [str(x).strip() for x in rel_values if str(x).strip()]

        if "stylesheet" not in rel_values:
            continue

        rel_str = " ".join(rel_values).strip()
        key = (href, rel_str)
        if key in seen:
            continue
        seen.add(key)

        link_strs.append(f'  <link href="{href}" rel="{rel_str}" />')

    return link_strs


# =========================
# Frontier extraction
# =========================

def find_body_to_frontier(body: Tag) -> Tuple[List[Tag], List[Tag]]:
    """
    Traverse downward from <body> along a single-child chain until the first
    node that has multiple element children. Return:
      - path_nodes: [body, ..., frontier_parent]
      - frontier_children: children of frontier_parent
    """
    path_nodes = [body]
    current = body

    while True:
        children = get_element_children(current)

        if len(children) >= 2:
            return path_nodes, children

        if len(children) == 1:
            current = children[0]
            path_nodes.append(current)
            continue

        return path_nodes, []


def build_scaffold_nodes(frontier_children: List[Tag]) -> List[dict]:
    nodes = []
    for idx, child in enumerate(frontier_children):
        nodes.append({
            "node_id": idx,
            "node": render_empty_tag_with_attrs(child, indent=0).strip()
        })
    return nodes


def build_scaffold_html(soup: BeautifulSoup) -> Optional[Tuple[List[dict], str]]:
    body = soup.body
    if body is None:
        return None

    stylesheet_links = extract_stylesheet_links(soup)
    path_nodes, frontier_children = find_body_to_frontier(body)

    if not frontier_children:
        return None

    scaffold_nodes = build_scaffold_nodes(frontier_children)

    lines = []
    lines.append("<html>")

    for link_line in stylesheet_links:
        lines.append(link_line)

    for depth, node in enumerate(path_nodes):
        lines.append(render_open_tag_with_attrs(node, indent=1 + depth))

    for child in frontier_children:
        lines.append(render_empty_tag_with_attrs(child, indent=1 + len(path_nodes)))

    for rev_idx, node in enumerate(reversed(path_nodes)):
        depth = len(path_nodes) - rev_idx
        lines.append(render_close_tag(node.name, indent=depth))

    lines.append("</html>")

    return scaffold_nodes, "\n".join(lines)


def build_output_text(scaffold_nodes: List[dict], scaffold_html: str) -> str:
    nodes_json = json.dumps(scaffold_nodes, ensure_ascii=False, indent=2)
    return f"Scaffold nodes:\n{nodes_json}\n\nScaffold HTML:\n{scaffold_html}"


def build_sample(idea: str, output_text: str) -> dict:
    return {
        "instruction": INSTRUCTION_TEMPLATE,
        "input": idea.strip(),
        "output": output_text.strip(),
    }


# =========================
# Main
# =========================

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    parquet_files = sorted(glob.glob(os.path.join(DATASET_ROOT, "*.parquet")))
    print(f"Found {len(parquet_files)} parquet shards under: {DATASET_ROOT}")

    total_count = 0
    kept_count = 0
    failed_count = 0

    with open(OUTPUT_PATH, "w", encoding="utf-8") as fout:
        for pq_file in tqdm(parquet_files, desc="Processing shards"):
            try:
                df = pd.read_parquet(pq_file)
            except Exception as e:
                print(f"[WARN] Failed to read parquet: {pq_file} | {e}")
                continue

            for _, row in df.iterrows():
                total_count += 1

                html = row.get("text", "")
                idea = row.get("llm_generated_idea", "")

                if not isinstance(html, str) or not html.strip():
                    failed_count += 1
                    continue
                if not isinstance(idea, str) or not idea.strip():
                    failed_count += 1
                    continue

                try:
                    soup = BeautifulSoup(html, "html.parser")
                except Exception:
                    failed_count += 1
                    continue

                result = build_scaffold_html(soup)
                if result is None:
                    failed_count += 1
                    continue

                scaffold_nodes, scaffold_html = result
                output_text = build_output_text(scaffold_nodes, scaffold_html)
                sample = build_sample(idea, output_text)

                fout.write(json.dumps(sample, ensure_ascii=False) + "\n")
                kept_count += 1

    print("\nDone.")
    print(f"Total samples : {total_count}")
    print(f"Kept samples  : {kept_count}")
    print(f"Failed samples: {failed_count}")
    print(f"Saved to      : {OUTPUT_PATH}")


if __name__ == "__main__":
    main()