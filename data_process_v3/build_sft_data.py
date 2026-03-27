"""
============================================================
WebSight v0.2 -> Stage1 SFT Training Data Builder (Runnable Scaffold Version)
============================================================

【处理思路】

WebSight v0.2 每条样本主要包含：
- image: 网页截图
- text: 完整 HTML
- llm_generated_idea: 网页意图描述

我们当前第一阶段要训练的目标，不再是“抽象语义骨架”，
而是更接近“可运行的结构脚手架（runnable structural scaffold）”。

也就是说，模型第一阶段生成的结果应该：
1. 仍然是 HTML 结构；
2. 尽量保留页面最关键的结构组织方式；
3. 保留原始 class 信息，让结果具备运行基础；
4. 保留样式依赖（至少 stylesheet link），这样输出结果才能真正渲染。

------------------------------------------------------------

【最终抽取规则】

1. 保留 <html>。
2. 保留原始 HTML 中的 stylesheet <link> 标签（通常是 Tailwind CDN）。
3. 从 <body> 出发，沿着 DOM 单链一路向下查找：
   - 如果当前节点只有 1 个 element child，则继续向下；
   - 直到找到第一个“拥有多个并行 element children”的节点。
4. 输出时保留：
   - <body> 本身（保留 class）
   - 从 body 到该骨架层父节点之间的单链路径节点（保留 class）
   - 该骨架层下所有并行 DOM 节点（保留 class）
5. 删除：
   - 所有文本内容
   - 所有更深层子树
   - 默认不保留除 class 外的其他属性（link 标签除外）

------------------------------------------------------------

【例子】

原始 HTML:
<body class="bg-gray-100">
  <div class="flex flex-col items-center justify-center h-screen">
    <h1 class="text-4xl font-bold">Welcome</h1>
    <p class="mt-4 text-lg">Some text</p>
    <div class="mt-8">...</div>
    <div class="mt-8">...</div>
  </div>
</body>

抽取结果:
<html>
  <link href="..." rel="stylesheet" />
  <body class="bg-gray-100">
    <div class="flex flex-col items-center justify-center h-screen">
      <h1 class="text-4xl font-bold"></h1>
      <p class="mt-4 text-lg"></p>
      <div class="mt-8"></div>
      <div class="mt-8"></div>
    </div>
  </body>
</html>

------------------------------------------------------------

【训练样本格式】

{
    "id": 0, 数据索引
    "stage1_instruction": "...", 生成脚手架的指令
    "stage2_instruction": "...", 生成最终网页的指令
    "input": "...", 网页意图描述
    "output": "...", 脚手架 HTML
    "gt": "..." 原始完整 HTML
}
"""

import os
import glob
import json
from typing import List, Optional, Tuple

import pandas as pd
from bs4 import BeautifulSoup, Tag
from tqdm import tqdm


# =========================
# 配置
# =========================

DATASET_ROOT = "/mnt/d/datasets/WebSight/v0.2"
OUTPUT_DIR = "../sft_data/v3"
OUTPUT_PATH = os.path.join(OUTPUT_DIR, "websight_sft_total.jsonl")

STAGE1_INSTRUCTION = """You are a professional frontend code generation expert.

Generate a shallow HTML scaffold based on the user's webpage idea.

Requirements:
- Output only HTML.
- Keep the html root, required stylesheet link tags, and the body-to-layout path.
- Include only the major structural layout elements needed to represent the page skeleton.
- Preserve shallow layout hierarchy and meaningful layout-related class attributes.
- Use empty elements for scaffold blocks.
- The scaffold should be directly renderable in a browser.

Do not include:
- text content
- placeholder text
- explanations
- comments
- images with src content
- buttons with labels
- forms with filled fields
- deep nested content
- detailed component internals

Focus on high-level page structure such as header, hero, main sections, columns, cards containers, and footer.
"""

STAGE2_INSTRUCTION = """You are a professional frontend code generation expert.

Generate the final runnable HTML webpage based on the user's webpage idea and the provided structural scaffold.

Requirements:
- Use the scaffold as the structural foundation of the page.
- Expand the scaffold into a complete, realistic, and visually coherent webpage.
- Preserve the overall layout structure and major DOM organization from the scaffold.
- Fill in appropriate content, sections, components, and styling details according to the webpage idea.
- The result must be valid, browser-renderable HTML.

When appropriate:
- add meaningful headings, paragraphs, buttons, cards, lists, navigation items, forms, and footer content
- use realistic placeholder text consistent with the webpage idea
- use suitable public image URLs for visual sections if images are needed

Do not:
- output explanations
- output markdown
- ignore the provided scaffold structure
- produce only a shallow skeleton
"""


# =========================
# DOM 工具函数
# =========================

def is_element(node) -> bool:
    return isinstance(node, Tag)


def get_element_children(node: Tag) -> List[Tag]:
    """
    返回当前节点的 element children，过滤掉文本、注释等。
    """
    return [c for c in node.children if is_element(c)]


def get_class_attr(tag: Tag) -> Optional[str]:
    """
    将 BeautifulSoup 中的 class list 转成字符串。
    """
    cls = tag.get("class", None)
    if not cls:
        return None
    if isinstance(cls, list):
        return " ".join(cls).strip()
    return str(cls).strip()


def render_open_tag(tag_name: str, class_attr: Optional[str] = None, indent: int = 0) -> str:
    pad = "  " * indent
    if class_attr:
        return f'{pad}<{tag_name} class="{class_attr}">'
    return f"{pad}<{tag_name}>"


def render_close_tag(tag_name: str, indent: int = 0) -> str:
    pad = "  " * indent
    return f"{pad}</{tag_name}>"


def render_empty_tag(tag_name: str, class_attr: Optional[str] = None, indent: int = 0) -> str:
    pad = "  " * indent
    if class_attr:
        return f'{pad}<{tag_name} class="{class_attr}"></{tag_name}>'
    return f"{pad}<{tag_name}></{tag_name}>"


# =========================
# 骨架层查找
# =========================

def find_body_to_frontier(body: Tag) -> Tuple[List[Tag], List[Tag]]:
    """
    从 body 出发沿单链向下，直到找到第一层拥有多个并行 element children 的节点。

    返回：
    - path_nodes: 从 body 开始，到 frontier_parent 为止的路径节点列表
                  例如 [body, div] 或 [body]
    - frontier_children: frontier_parent 下的并行 element children
    """
    path_nodes = [body]
    current = body

    while True:
        children = get_element_children(current)

        # 找到真正的并行骨架层
        if len(children) >= 2:
            return path_nodes, children

        # 单链继续向下
        if len(children) == 1:
            current = children[0]
            path_nodes.append(current)
            continue

        # 没有 element children，说明这个页面很极端；退化为当前节点本身
        return path_nodes, []


# =========================
# 资源标签抽取
# =========================

def extract_stylesheet_links(soup: BeautifulSoup) -> List[str]:
    """
    提取 stylesheet link 标签，原样保留常见关键属性。
    为了让 scaffold 能运行，这里保留：
    - href
    - rel
    """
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
# Scaffold 抽取
# =========================

def extract_runnable_scaffold(html: str) -> Optional[str]:
    """
    从完整 HTML 中抽取 runnable structural scaffold。
    """
    try:
        soup = BeautifulSoup(html, "html.parser")
    except Exception:
        return None

    body = soup.body
    if body is None:
        return None

    stylesheet_links = extract_stylesheet_links(soup)
    path_nodes, frontier_children = find_body_to_frontier(body)

    lines = []
    lines.append("<html>")

    # 保留 stylesheet links
    for link_line in stylesheet_links:
        lines.append(link_line)

    # path_nodes 一定至少有 body
    # 我们要保留 body -> ... -> frontier_parent 这条路径
    # frontier_children 作为最后一层并行节点
    for depth, node in enumerate(path_nodes):
        class_attr = get_class_attr(node)
        lines.append(render_open_tag(node.name, class_attr, indent=1 + depth))

    # 输出 frontier_children（如果有）
    for child in frontier_children:
        class_attr = get_class_attr(child)
        lines.append(render_empty_tag(child.name, class_attr, indent=1 + len(path_nodes)))

    # 逆序闭合 path
    for rev_idx, node in enumerate(reversed(path_nodes)):
        depth = len(path_nodes) - rev_idx
        lines.append(render_close_tag(node.name, indent=depth))

    lines.append("</html>")

    return "\n".join(lines)


# =========================
# 构造训练样本
# =========================

def build_sample(sample_id: int, idea: str, scaffold: str, gt_html: str) -> dict:
    return {
        "id": sample_id,
        "stage1_instruction": STAGE1_INSTRUCTION,
        "stage2_instruction": STAGE2_INSTRUCTION,
        "input": idea.strip(),
        "output": scaffold.strip(),
        "gt": gt_html.strip(),
    }


# =========================
# 主流程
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

                scaffold = extract_runnable_scaffold(html)
                if scaffold is None:
                    failed_count += 1
                    continue

                sample = build_sample(kept_count, idea, scaffold, html)
                fout.write(json.dumps(sample, ensure_ascii=False) + "\n")
                kept_count += 1

    print("\nDone.")
    print(f"Total samples : {total_count}")
    print(f"Kept samples  : {kept_count}")
    print(f"Failed samples: {failed_count}")
    print(f"Saved to      : {OUTPUT_PATH}")


if __name__ == "__main__":
    main()