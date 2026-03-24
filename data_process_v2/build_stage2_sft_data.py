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
OUTPUT_PATH = os.path.join(OUTPUT_DIR, "stage2_slot_fill_train.jsonl")

INSTRUCTION_TEMPLATE = (
    "You are a professional frontend code generation expert. "
    "Generate the full HTML content for the target scaffold node based on the webpage description and the existing scaffold."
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


def build_scaffold_html(soup: BeautifulSoup) -> Optional[Tuple[List[dict], str, List[Tag]]]:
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

    return scaffold_nodes, "\n".join(lines), frontier_children


# =========================
# Sample builders
# =========================

def build_input_text(
    idea: str,
    scaffold_nodes: List[dict],
    scaffold_html: str,
    target_node_id: int,
    target_node_html: str
) -> str:
    nodes_json = json.dumps(scaffold_nodes, ensure_ascii=False, indent=2)

    return (
        f"Webpage idea:\n{idea.strip()}\n\n"
        f"Scaffold nodes:\n{nodes_json}\n\n"
        f"Existing scaffold:\n{scaffold_html}\n\n"
        f"Target scaffold node id: {target_node_id}\n"
        f"Target scaffold node:\n{target_node_html}"
    )


def build_sample(input_text: str, output_html: str) -> dict:
    return {
        "instruction": INSTRUCTION_TEMPLATE,
        "input": input_text,
        "output": output_html.strip(),
    }


# =========================
# Main
# =========================

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    parquet_files = sorted(glob.glob(os.path.join(DATASET_ROOT, "*.parquet")))
    print(f"Found {len(parquet_files)} parquet shards under: {DATASET_ROOT}")

    total_pages = 0
    failed_pages = 0
    total_samples = 0

    with open(OUTPUT_PATH, "w", encoding="utf-8") as fout:
        for pq_file in tqdm(parquet_files, desc="Processing shards"):
            try:
                df = pd.read_parquet(pq_file)
            except Exception as e:
                print(f"[WARN] Failed to read parquet: {pq_file} | {e}")
                continue

            for _, row in df.iterrows():
                total_pages += 1

                html = row.get("text", "")
                idea = row.get("llm_generated_idea", "")

                if not isinstance(html, str) or not html.strip():
                    failed_pages += 1
                    continue
                if not isinstance(idea, str) or not idea.strip():
                    failed_pages += 1
                    continue

                try:
                    soup = BeautifulSoup(html, "html.parser")
                except Exception:
                    failed_pages += 1
                    continue

                result = build_scaffold_html(soup)
                if result is None:
                    failed_pages += 1
                    continue

                scaffold_nodes, scaffold_html, frontier_children = result

                if len(scaffold_nodes) != len(frontier_children):
                    failed_pages += 1
                    continue

                for node_info, child in zip(scaffold_nodes, frontier_children):
                    target_node_id = node_info["node_id"]
                    target_node_html = node_info["node"]
                    output_html = str(child).strip()

                    if not output_html:
                        continue

                    input_text = build_input_text(
                        idea=idea,
                        scaffold_nodes=scaffold_nodes,
                        scaffold_html=scaffold_html,
                        target_node_id=target_node_id,
                        target_node_html=target_node_html
                    )
                    sample = build_sample(input_text, output_html)

                    fout.write(json.dumps(sample, ensure_ascii=False) + "\n")
                    total_samples += 1

    print("\nDone.")
    print(f"Total pages   : {total_pages}")
    print(f"Failed pages  : {failed_pages}")
    print(f"Stage2 samples: {total_samples}")
    print(f"Saved to      : {OUTPUT_PATH}")


if __name__ == "__main__":
    main()