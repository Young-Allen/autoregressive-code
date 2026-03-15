# 两阶段网页生成数据设计文档

## 1. 总体思路

当前网页生成任务采用两阶段方案：

### 第一阶段：生成网页骨架
输入网页意图描述，输出该网页的高层骨架结构。这里的“骨架”不仅包括浅层 HTML scaffold，还需要显式给出当前页面包含哪些骨架槽位（slot），以便后续第二阶段能够针对指定骨架进行补全。

第一阶段的目标不是直接生成完整网页内容，而是生成两部分中间结果：第一部分是页面包含哪些高层骨架，第二部分是这些骨架对应的基础 HTML 外壳。这样生成结果既保留网页的整体结构信息，也能为下一阶段提供明确的补全目标。

### 第二阶段：补全指定骨架内容
输入网页意图、第一阶段生成的网页骨架，以及当前需要补充的骨架名称或骨架 ID，输出该骨架的具体 HTML 内容。

第二阶段的目标是让模型能够针对某一个骨架局部生成内容，从而支持后续按骨架粒度进行并行生成。也就是说，第一阶段负责“先搭框架”，第二阶段负责“往指定框架里填内容”。

### 第三阶段：整体修复与整合
第三阶段不单独训练，而是在推理时将前两个阶段得到的结果交给一个带特殊修复指令的 agent 进行检查和修复。该阶段主要用于解决局部生成结果之间可能存在的风格不一致、结构不协调、标签不闭合或内容冲突等问题，从而得到最终较完整的网页代码。

---

## 2. 第一阶段数据设计

### 2.1 第一阶段任务定义
输入为网页意图描述（webpage idea），输出为页面骨架列表以及带骨架占位信息的浅层 HTML scaffold。第一阶段强调的是页面结构规划能力，即让模型先学会根据描述推断一个网页大致由哪些部分构成，以及这些部分在 HTML 中的大致布局关系。

### 2.2 第一阶段输出应包含的内容
第一阶段输出包含两部分：

第一部分是骨架列表，用于显式说明当前页面有哪些高层骨架区域。例如可以是：

```json
["header", "main", "footer"]
````

也可以是：

```json
["nav", "hero", "content", "footer"]
```

骨架名称不要求完全固定，但应尽量保持稳定、通用，并便于第二阶段引用。

第二部分是骨架对应的网页 scaffold，即浅层 HTML 结构。该部分应保留：

* `<html>`
* stylesheet `<link>`
* `<body>`
* 第一层高层骨架节点
* 原始 class 属性

同时不保留：

* 文本内容
* 深层子节点
* 图片、按钮、表单等具体内容
* 除 class 外的大部分属性（link 标签除外）

### 2.3 第一阶段训练样本格式

第一阶段训练数据采用如下格式：

```json
{
  "instruction": "你是一个专业的前端代码生成专家，你需要根据用户的问题生成对应的网页骨架结构。包括具体的网页代码和骨架的数据。",
  "input": "Consulting Firm: A clean, professional design with a full-width image and a tagline, a left column for the main navigation menu, and a right column for featuring key staff members and their service offerings. A muted color palette evokes trust and expertise.",
  "output": "有哪些骨架：[\"header\", \"main\"]\n骨架对应的网页：\n<html>\n  <link href=\"https://cdn.jsdelivr.net/npm/tailwindcss@2.2.19/dist/tailwind.min.css\" rel=\"stylesheet\" />\n  <body class=\"bg-gray-100 font-sans leading-normal tracking-normal\">\n    <header class=\"flex items-center justify-between flex-wrap bg-teal-500 p-6\"></header>\n    <main class=\"container mx-auto\"></main>\n  </body>\n</html>"
}
```

### 2.4 第一阶段数据处理原则

从原始完整 HTML 中自动抽取第一阶段训练目标时，遵循以下规则：

1. 保留 `<html>`；
2. 保留原始 HTML 中的 stylesheet `<link>` 标签；
3. 从 `<body>` 出发，提取页面的高层并行骨架节点；
4. 每个高层骨架节点只保留自身标签和 class；
5. 删除其内部具体内容；
6. 最终生成“骨架列表 + scaffold HTML”的联合输出。

### 2.5 第一阶段骨架命名规则

为了让第二阶段更稳定，第一阶段需要对第一层骨架节点进行简单归一化命名。

优先按标签名归一化：

* `header` -> `header`
* `main` -> `main`
* `footer` -> `footer`
* `nav` -> `header`

如果标签语义不明显，则结合 class 名做启发式判断。例如：

* class 中包含 `nav`、`navbar`、`menu`、`topbar`，则归为 `header`
* class 中包含 `hero`、`banner`，则归为 `hero`
* class 中包含 `footer`，则归为 `footer`
* class 中包含 `sidebar`，则归为 `sidebar`
* 其他默认归为 `section` 或 `main`

如果存在多个重复区域，则可加编号，例如：

* `section_1`
* `section_2`

---

## 3. 第二阶段数据设计

### 3.1 第二阶段任务定义

输入为网页意图描述、第一阶段生成的网页骨架，以及当前需要补充的骨架名称；输出为对应骨架的具体 HTML 内容。第二阶段强调的是局部骨架补全能力，即让模型能够在给定整体网页骨架的前提下，只针对一个指定区域生成内容。

### 3.2 第二阶段输入应包含的内容

第二阶段输入建议包含三部分内容。

第一部分是网页意图描述，即原始网页需求描述，用来保证局部内容生成与整体页面需求一致。

第二部分是现有网页骨架，即第一阶段生成的 scaffold HTML。它提供了整个网页当前的结构上下文，使模型知道当前骨架在全局中的位置。

第三部分是当前待补全的骨架名称。例如可以是：

* `header`
* `main`
* `hero`
* `footer`

这样模型在第二阶段就能够明确知道当前应该生成哪一部分内容，而不是重新生成整个页面。

### 3.3 第二阶段训练样本格式

第二阶段训练数据采用如下格式：

```json
{
  "instruction": "你是一个专业的前端代码生成专家，你需要根据用户的问题和已有的对应其描述的网页的骨架去生成对应的网页骨架的具体内容。",
  "input": "Consulting Firm: A clean, professional design with a full-width image and a tagline, a left column for the main navigation menu, and a right column for featuring key staff members and their service offerings. A muted color palette evokes trust and expertise.\n现有的网页骨架：\n<html>\n  <link href=\"https://cdn.jsdelivr.net/npm/tailwindcss@2.2.19/dist/tailwind.min.css\" rel=\"stylesheet\" />\n  <body class=\"bg-gray-100 font-sans leading-normal tracking-normal\">\n    <header class=\"flex items-center justify-between flex-wrap bg-teal-500 p-6\"></header>\n    <main class=\"container mx-auto\"></main>\n  </body>\n</html>\n需要补充的具体骨架内容：header",
  "output": "<header class=\"flex items-center justify-between flex-wrap bg-teal-500 p-6\">\n  <div class=\"text-white font-bold text-xl\">Consulting Firm</div>\n  <nav>\n    <ul class=\"flex space-x-6 text-white\">\n      <li><a href=\"#services\">Services</a></li>\n      <li><a href=\"#team\">Team</a></li>\n      <li><a href=\"#contact\">Contact</a></li>\n    </ul>\n  </nav>\n</header>"
}
```

### 3.4 第二阶段数据处理原则

从原始完整 HTML 中自动构造第二阶段训练样本时，遵循以下规则：

1. 先提取第一阶段骨架 scaffold；
2. 识别 scaffold 中每一个高层骨架节点；
3. 对于每一个骨架节点，将其作为一个单独训练样本；
4. 输入中包含完整网页意图、完整 scaffold 和目标骨架名称；
5. 输出为该骨架节点在原始 HTML 中对应的完整内容；
6. 因此，一条原始网页样本通常可以拆分为多个第二阶段训练样本。

```
```
