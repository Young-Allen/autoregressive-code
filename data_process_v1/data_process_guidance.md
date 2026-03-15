# 实验记录：Instruction 强化训练对 Shallow Scaffold 生成的影响分析

## 1. 实验目标

本实验旨在验证：**通过强化 instruction 描述（更严格的规则约束），是否可以引导大模型稳定生成 shallow HTML scaffold，而非完整网页结构。**
我们希望模型仅生成浅层结构骨架，而避免：

* 深层嵌套
* 文本内容
* 图片、按钮、表单
* placeholder 注释
* 完整网页布局补全行为

---

## 2. 数据处理逻辑

### 2.1 数据来源

使用现有 WebSight 网页描述数据，输入形式为网页 idea 的自然语言描述，例如：

> Consulting Firm: A clean, professional design with a full-width image and a tagline, a left column for the main navigation menu, and a right column for featuring key staff members and their service offerings.

---

### 2.2 Instruction 改写策略

本次实验未改变输入 idea，仅对 instruction 进行了强化改写。

#### 原始方向（早期版本）

模型任务更接近：

> Generate a runnable HTML scaffold

#### 当前强化版本

改为更严格约束形式：

* 指定 shallow scaffold
* 明确保留内容范围
* 明确禁止生成项

system prompt 主要规则为：

**允许生成：**

* html root
* 必要 stylesheet link
* body → skeleton path
* 第一层并列 scaffold 元素
* 原始 class 属性

**禁止生成：**

* DOCTYPE
* head/meta/title
* 文本内容
* 图片
* 按钮/表单
* 深层嵌套
* 解释文本

**instruction**：
```
"Generate a shallow HTML scaffold based on the webpage idea."
"Keep only the HTML root, required stylesheet link tags, the body-to-skeleton path, the first parallel scaffold DOM elements, and their original class attributes."
"Do not generate DOCTYPE, head, meta, title, text, images, buttons, forms, explanations, or deep nested content."
"Output only the shallow scaffold HTML."
```


**system_prompt:** >
```
    You are a shallow DOM scaffold generator.
    Generate only a shallow HTML scaffold from the user's webpage idea.
    Keep only:
    - the html root
    - required stylesheet link tags
    - the body-to-skeleton path
    - the first parallel scaffold DOM elements
    - their original class attributes
    Do not generate:
    - DOCTYPE
    - head
    - meta
    - title
    - text content
    - images
    - buttons
    - forms
    - deep nested content
    - explanations
    - markdown
    Output only the scaffold HTML.
```

---

### 2.3 Target 输出形式

训练 target 保持 HTML scaffold 形式，例如：

```html
<html>
  <link
    href="https://cdn.jsdelivr.net/npm/tailwindcss@2.2.19/dist/tailwind.min.css"
    rel="stylesheet"
  />
  <body class="bg-gray-100">
    <header class="bg-white p-4 flex items-center justify-between"></header>
    <main class="container mx-auto p-4"></main>
    <footer class="bg-white p-4 text-center text-gray-600"></footer>
  </body>
</html>
```

即：

* 保留 HTML 表达形式
* 保留 class
* 保留 wrapper path
* 但去除网页骨架内的具体内容

---

## 3. 训练设定

模型：

* Base：Qwen2.5-Coder-14B-Instruct
* 微调方式：LoRA

LoRA 设置：

* rank = 16
* target modules = q/k/v/o + FFN projection
* bf16 训练

训练数据：

* instruction 改写版 scaffold 数据
* SFT 第一阶段训练

---

## 4. 实验现象

在同一 prompt、相同 decoding 设置下：

### Base 输出

生成：

* `<img>`
* `<h1>`
* placeholder 注释
* 更完整 layout

```html
<html>
  <link rel="stylesheet" href="styles.css">
  <body>
    <div class="hero-image"></div>
    <div class="content-container">
      <div class="course-modules-grid"></div>
      <div class="faculty-bios-grid"></div>
    </div>
  </body>
</html>
```

### LoRA 输出

**与 Base 完全一致（逐字一致）**

包括：

* HTML 结构
* 标签
* 注释
* 文本
* 顺序

无可观察差异。

```html
<html>
  <link rel="stylesheet" href="styles.css">
  <body>
    <div class="hero-image"></div>
    <div class="content-container">
      <div class="course-modules-grid"></div>
      <div class="faculty-bios-grid"></div>
    </div>
  </body>
</html>
```

---

## 5. 结果分析

### 5.1 说明 LoRA 未改变生成分布

该结果表明：

> LoRA 学到的偏移不足以改变 greedy decoding 的最优 token 路径。

即：

* 模型仍遵循原生网页生成先验
* instruction 强化未形成足够训练信号

---

### 5.2 根本原因分析

#### (1) 任务表示仍过于接近 base 能力

当前 target 仍然是：

> “简化网页 HTML”

而非真正不同任务。

对于 coder 模型而言：

* scaffold ≈ incomplete webpage
* incomplete webpage ≈ expandable webpage

因此模型自然补全。

---

#### (2) instruction 的约束弱于生成先验

即使明确写：

> Do not generate images/text

模型仍生成，因为：

* HTML completion 是高概率路径
* LoRA 偏移不足以改变 token ranking

---

#### (3) target 与 base 分布重叠过大

当前 target：

* HTML语法完整
* class 丰富
* wrapper合理

这些都与 base 原生输出分布高度重合。

---

## 6. 结论

本实验可以得出明确结论：

> **在当前任务定义与 target 表示下，仅通过强化 instruction 并不能显著改变模型生成行为。**

更准确地说：

> instruction 改写带来的训练增益，被 base 模型的网页生成先验完全淹没。

1. 致命的工程链路 Bug（最高概率）
当 Base 和 LoRA 输出完全一致时，90% 的情况是由于在推理（Inference）阶段，LoRA 权重被“静音”了。
- LoRA 权重未正确挂载： 推理脚本中只加载了 Base 模型，或者 PeftModel.from_pretrained 的路径指向错误，导致推理时实际在“裸奔”。
- Chat Template (对话模板) 严重不匹配： 您使用的是 Qwen2.5-Coder-14B-Instruct，这是一个经过极其严格 ChatML 格式（<|im_start|>system...）微调的模型。如果您的训练数据是以严格的 ChatML 格式打包的，但推理时的代码没有套用完全相同的模板，LoRA 适配器就不会被激活。因为 LoRA 权重是绑定在特定的 Prompt 格式上下文中的。
- Loss 掩码（Masking）配置错误： 在构建训练数据时，通常需要将 Input（System + User）的 Labels 设为 -100，只计算 Output 阶段的 Loss。如果配置写反了，或者全设成了 -100，模型的 Loss 看起来在降（其实是假的），但梯度实际上为 0，LoRA 权重根本没有更新。

2. 超参数导致“梯度消失”或“更新过弱”
如果在工程代码确认无误的情况下依然如此，那么说明 LoRA 权重虽然加上去了，但里面的值几乎全是 0，未能对 Base 模型的特征空间产生任何扰动。
- Learning Rate 过低： 对于代码类任务，LoRA 的学习率如果设在 $10^{-5}$ 以下，可能根本无法撼动 14B 模型的坚固先验。
- LoRA Alpha 缩放比例不对： LoRA 的实际更新步长是受 lora_alpha / r 缩放的。如果您的 rank 设了 16，但 alpha 设了 1 或者更低，梯度的影响会被极度压缩。通常建议 alpha = 2 * r（即设为 32）。
- 算力未被充分压榨： 您的实验环境配备了 Ada 6000 这样拥有 48GB 超大显存的顶级算力卡。目前的设定（Rank 16）其实非常保守。既然显存充裕，完全可以拉高 Batch Size 或者将 Rank 拉到 32 甚至 64，强行增大训练信号的注入量。

---

## 7. 反思与下一步方向

本实验结果表明：

> 后续优化重点不应继续集中在 instruction wording，而应调整 target 表示方式。

下一步建议实验方向：

### (1) 去 class 的纯结构 scaffold。并且在指令中加入
例如：

```html
<body>
  <header></header>
  <main></main>
  <footer></footer>
</body>
```

更接近“结构任务”。

---

### (2) 极简 shallow 表达（下策，和我们的任务目标不符）

例如：

```html
<body>
  <div></div>
  <div></div>
</body>
```

只学习：

* 数量
* 顺序
* 层级

---

### (3) 改为结构序列预测

例如：

```
body > header | main | footer
```

或：

```json
["header","main","footer"]
```

以彻底脱离 HTML completion 先验。

---

## 8. 本实验价值

尽管结果为“无明显效果”，但该实验具有重要意义：

* 排除了 instruction 不够强的可能性
* 排除了 LoRA 未加载问题
* 排除了 decoding 设置干扰
* 明确指向任务建模问题

为后续数据与任务重设计提供关键依据。

---
