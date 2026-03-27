下面给你一份**可以直接在面试中使用的回答模板**，同时包含：

1. 为什么使用 **DOM Tree Similarity + CodeBLEU**
2. 为什么不能直接用普通 HTML 精确匹配
3. 这两个指标的**计算方法（可口述）**
4. 为什么 base 分数低是合理的
5. 如何应对面试官质疑

你可以直接记住核心逻辑即可，不需要逐字背。

---

# 一、整体回答逻辑（面试时先说这段）

> 我的任务不是直接生成完整网页，而是先生成一个 DOM scaffold，也就是网页的高层布局骨架，例如 header、main、footer、section 等结构。
>
> 因此在 Stage1 评估时，如果直接用 token-level HTML 精确匹配，会过度惩罚 class、style、甚至内容节点的差异，而这些并不是 scaffold 任务的核心目标。
>
> 所以我使用了两个常见的代码生成指标：
>
> **DOM Tree Similarity**：衡量预测 HTML 的布局结构是否和 Ground Truth 一致
> **CodeBLEU**：衡量生成 HTML 在 token 和语法层面的相似度
>
> 其中 DOM Tree Similarity 使用 coarse-grained DOM，只保留布局标签，从 body 开始比较树结构，这样可以更公平地评估模型的布局规划能力，而不是惩罚实现细节差异。

---

# 二、DOM Tree Similarity 的计算方法（重点）

如果面试官问：

> DOM Tree Similarity 是怎么计算的？

可以按这个逻辑回答：

---

## Step1：将 HTML 转换为 DOM 树

HTML 可以看成一棵树，例如：

```html
<body>
  <header></header>
  <main>
    <section></section>
  </main>
  <footer></footer>
</body>
```

对应 DOM 结构：

```
body
 ├── header
 ├── main
 │    └── section
 └── footer
```

---

## Step2：构造“粗粒度布局树”

由于 Stage1 的目标是生成网页骨架，而不是完整页面，我们只保留布局相关标签：

```
body
header
nav
main
footer
section
aside
div
```

忽略：

```
class
style
文本节点
img
p
h1
button
span
meta
script
link
title
```

同时从 `<body>` 开始，而不是 `<html>`，避免 head 中的 style 等信息影响结构相似度。

这样可以保证：

> 我们比较的是布局结构，而不是实现细节。

---

## Step3：计算 Tree Edit Distance

然后使用 Tree Edit Distance（树编辑距离）：

衡量把预测树变成 GT 树需要多少步操作：

允许的操作：

* 插入节点
* 删除节点
* 替换节点

例如：

```
GT:
body
 ├── header
 ├── main
 └── footer

Pred:
body
 ├── header
 └── main
```

需要插入一个 footer 节点。

---

## Step4：归一化为相似度

最终相似度定义为：

[
DOMTreeSimilarity
=================

1 - \frac{TreeEditDistance(T_{pred}, T_{gt})}{\max(|T_{pred}|, |T_{gt}|)}
]

取值范围：

```
0 → 完全不同
1 → 完全一致
```

---

## 一句话总结 DOM Tree Similarity

> DOM Tree Similarity 通过比较预测 HTML 和 GT 的布局 DOM 树结构，计算两棵树的编辑距离，并归一化为 0–1 的结构相似度，用于衡量页面骨架是否一致。

---

# 三、CodeBLEU 的计算方法

如果面试官问：

> CodeBLEU 是怎么计算的？

可以这样回答：

---

## 为什么不用普通 BLEU？

普通 BLEU 只比较 token overlap，例如：

```
<header>
<header>
<header>
```

但代码生成中：

```
结构关系也很重要
```

例如：

```
<header>
<main>
<footer>
```

和：

```
<footer>
<header>
<main>
```

token 类似，但结构完全不同。

---

## CodeBLEU 结合了多种信息

CodeBLEU 主要考虑：

### 1. n-gram match

比较 token 序列的重合程度：

例如：

```
<body>
<div>
</div>
</body>
```

如果 token 相似，分数会更高。

---

### 2. weighted n-gram match

对重要 token 给予更高权重，例如：

```
<header>
<footer>
<section>
```

比普通文本 token 更重要。

在 HTML 中：

tag token 权重大于普通文本。

---

## 在 HTML 中的计算方式

因为标准 CodeBLEU 实现主要支持编程语言（Python、Java 等），
所以我们使用 HTML 版简化 CodeBLEU：

步骤：

### Step1：tokenize HTML

例如：

```html
<body class="bg-gray-100">
  <div></div>
</body>
```

token 序列：

```
<body>
class="bg-gray-100"
<div>
</div>
</body>
```

---

### Step2：计算 BLEU 分数

计算：

1-gram
2-gram
3-gram
4-gram

匹配程度。

---

### Step3：计算 weighted BLEU

对 HTML tag token 赋予更高权重，例如：

```
<header>
<section>
<footer>
```

比普通文本更重要。

---

### Step4：合并两个分数

最终：

[
CodeBLEU_{html}
===============

0.5 \cdot BLEU_{ngram}
+
0.5 \cdot BLEU_{weighted}
]

取值范围：

```
0 → 完全不相似
1 → 完全一致
```

---

## 一句话总结 CodeBLEU

> CodeBLEU 衡量生成 HTML 在 token 和语法结构层面的相似程度，同时对 HTML 标签 token 给予更高权重，使其更适合评估代码结构。

---

# 四、为什么 base 分数很低（面试官一定会问）

你可以这样回答：

> base model 在预训练中主要学习的是生成完整网页代码，而不是 scaffold 结构。
>
> 而我们的 Stage1 任务要求模型输出一个较浅层的布局骨架，例如 div container 或 section 结构。
>
> 因此 base 模型往往生成：
>
> header + main + footer + content
>
> 而不是：
>
> 简化的 scaffold layout。
>
> 在 coarse-grained DOM Tree Similarity 上，这种输出与 GT scaffold 的结构差异较大，因此得分较低。
>
> 经过 LoRA 微调后，模型学会输出符合 scaffold 协议的结构，因此 DOM Tree Similarity 提升明显。

---

# 五、如何解释 0.63 这个结果

可以这样说：

> DOM Tree Similarity 达到 0.63，说明模型通常能够生成与 GT 大体一致的布局骨架，但在局部层级和块划分上仍存在差异。
>
> 这说明 Stage1 主要提升的是：
>
> 高层结构规划能力
>
> 而不是完全重建 GT HTML。

这会显得你非常客观。

---

# 六、最简洁面试版本（30秒）

如果面试时间紧，可以这样回答：

> 我们用两个指标评估 Stage1 scaffold generation：
>
> DOM Tree Similarity 和 CodeBLEU。
>
> DOM Tree Similarity 是在 coarse-grained DOM 上计算的，我们从 body 开始构造布局树，只保留 header、main、section、div 等布局标签，忽略 class 和深层内容节点，然后用 tree edit distance 计算结构相似度并归一化到 0–1。
>
> CodeBLEU 则衡量生成 HTML 在 token 层面的相似度，同时对 HTML 标签给予更高权重，使其更适合代码结构评估。
>
> 实验结果表明，我们的方法在 DOM Tree Similarity 上从 0.057 提升到 0.634，说明模型学会生成更符合 scaffold 协议的页面骨架结构。

---

如果你愿意，我可以再帮你准备一个：

**如果面试官质疑“为什么不用视觉指标”的回答版本**。
