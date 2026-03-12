# WebSight 前端代码生成数据集清洗与构建方案

## 1. 项目背景与目标
针对大语言模型（如 DeepSeek、Qwen）在“Block-level AutoRegressive”任务中的微调需求，原始 WebSight 数据集存在标签粒度粗、HTML 结构冗余、组件上下文不连贯等问题。本项目设计并实现了一套端到端的数据清洗与重构 Pipeline，旨在提取高质量的**增量生成（Rollout）**数据，赋予模型真正的“页面级语义规划”能力。

## 2. Phase 1: 原始数据解析与清单构建 (Dataset Builder)
本阶段的核心目标是从海量且嘈杂的原始 WebSight HTML 数据中，提取出具有独立语义的前端区块（Blocks），并完成样式与结构的解耦。

* **DOM 树清洗与节点追踪：**
  * 利用 `BeautifulSoup` 剔除对视觉渲染无直接贡献的噪音节点（如 `<script>`, `<iframe>`, ``）。
  * 遍历 DOM 树并为有效节点注入唯一标识符（`data-oai-uid`），确保在后续的样式分配与层级重构中能够精准追踪元素。
* **CSS 样式解耦与精准映射：**
  * 通过正则表达式深度解析 `<style>` 标签中的 CSS 规则。
  * 实现了一套轻量级的选择器匹配引擎（Selector Matching Engine），判断样式的作用域。将作用于 `body` 或通配符的规则归入 `Global style`；将特定区块独有的规则精准提取为 `Target block style hint`（局部样式提示），极大提升了模型对当前生成任务的样式聚焦能力。
* **启发式语义区块发现 (Semantic Block Discovery)：**
  * 摒弃低效的按行切分，基于 HTML5 语义化标签（如 `<nav>`, `<main>`, `<footer>`）、DOM 节点深度、子树规模以及 Class/ID 关键词（如 `hero`, `cards`, `testimonial`），设计打分机制，精准切割并识别页面的核心宏观模块。
* **增量推演任务构造 (Rollout Task Formulation)：**
  * 将页面重构为 `[上下文指令] -> [目标输出]` 的 SFT 训练格式。模型需要根据全局页面规划（Layout summary）、已生成的前置区块序列（Previous blocks）以及当前区块的样式提示，生成下一个目标区块代码。

## 3. Phase 2: 高质量数据过滤与上下文一致性校验 (Dataset Filter)
本阶段旨在解决大模型训练中最致命的“幻觉”与“逻辑断层”问题，确保数据在宏观规划和微观输出上绝对对齐。

* **HTML 碎片标准化 (DOM Unwrapping)：**
  * 编写清洗脚本，自动识别并剥离模型输出结果中冗余的 `<html><body>` 外壳包裹，确保模型学习到的是纯粹的“组件级”代码块。
* **标签细化与全局状态同步 (State Synchronization)：**
  * **动态细化：** 针对第一阶段过于粗泛的 `content` 标签，通过提取 DOM 结构签名（Structure Signature）和计算直接子节点重复率（如重复的 `<article>` 或 `.card`），将其二次细化为 `gallery`, `cards`, `list`, `form` 等高精度标签。
  * **两步更新机制 (Pass 1 & Pass 2)：** 引入“预计算-全量重写”机制。一旦某个区块的标签被细化，脚本会同步逆向重写该页面的整体宏观规划（Layout summary）、执行序列（Block sequence）以及历史提示（Next block hint），彻底消除训练数据中“全局指令与局部任务脱节”的逻辑 Bug。
* **多维反噪音与防退化过滤 (Anti-Degradation Filtering)：**
  * **拦截“Item-Level”复读机：** 引入区块碎片化评估逻辑，计算同页面内相似 HTML 结构的连续重复率。精准狙击并过滤连续输出平级元素的脏数据（如连续生成 4 个独立的 `<li>` 或 `.product`），强制模型学习“页面级 Section”的封装，而非退化为列表项续写器。
  * **样式逃逸过滤：** 剔除那些在 `Target block style hint` 中获得了明确 Class/ID 指示，但在最终输出中却强行使用内联样式（Inline Style）暴力布局的低质量样本。
  * **弱语义容器剔除：** 过滤掉仅包含大段长文本但缺乏有效 DOM 树结构的冗余 `<div>` 容器。

## 4. 产出与业务价值
经过这两道 Pipeline 的严格清洗、重构与校验，成功将非结构化的 Web 爬虫数据，转化为逻辑严密、上下文高度自洽的 JSONL 监督微调数据集。该数据集能够有效引导大语言模型掌握从全局布局规划到局部组件实现的前端工程化思维。

## 产出总结
该数据集通过两阶段 Pipeline 处理：首先深度解析原始 HTML/CSS，解耦并提取语义化组件；随后应用严格的启发式规则过滤低质量“复读机”碎片数据，并进行全局标签状态同步。最终得到的是高度结构化的 JSONL 格式 SFT 训练集，每条样本包含清晰的宏观页面规划（Layout）、历史区块上下文（Previous Blocks）、精准局部样式提示（Style Hints）以及标准化的目标组件代码（Output），使模型能够直接学习渐进式、具有全局规划能力的前端页面生成。

## 简历 Bullet Points (核心贡献)
- 主导 SFT 数据工程 Pipeline： 针对大语言模型在“零代码前端生成”任务中的微调需求，设计并实现基于 WebSight 数据集的端到端清洗与重构 Pipeline，产出高质量的增量生成 (Rollout) 训练集。

- DOM 解析与样式解耦： 深度解析 DOM 树与 CSS 规则，摒弃按行切分，基于 HTML5 语义化标签、DOM 树深度及 Class/ID 特征构建启发式打分机制，实现页面核心区块的精准切割与样式解耦（区分 Global Style 与 Target Block Style）。

- 上下文一致性与防退化治理： 针对微调数据中常见的“指令与上下文脱节”痛点，设计两步 (Pass 1 & Pass 2) 全局状态同步算法，动态细化区块标签并逆向重写宏观布局指令；消除逻辑断层 Bug。

- 高质量启发式反噪音过滤： 引入区块碎片化评估逻辑，通过计算 DOM 结构签名 (Structure Signature) 的重复率，精准拦截并过滤“Item-level”循环生成的低质量数据，避免模型退化为“列表项续写器”，保障 SFT 语料的纯净度与语义完整性。