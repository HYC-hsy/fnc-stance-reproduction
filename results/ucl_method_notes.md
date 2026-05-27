# UCL Method Notes

这份笔记用于记录 UCL Top-3 复现中已经明确的**方法理解**与**后续优化启发**。

它的用途不是替代正式实验结果，而是帮助：

1. 近期项目汇报时说明“为什么要复现 UCL”
2. 在 Stage 2 实现过程中避免把方法理解得过于简单
3. 为 Stage 3 之后的改进模型提供有根据的出发点

---

## 1. UCL 方法不是“单纯看相似度”

UCL 的核心输入特征是：

1. `headline TF vector`
2. `body TF vector`
3. `headline-body TF-IDF cosine similarity`

因此它不是只用一个“标题和正文有多像”的分数来做分类。

更准确地说，它把任务拆成了两个层面：

1. **整体相关性层面**
   - 标题和正文是否大致围绕同一主题
   - 这一层主要由 `TF-IDF cosine similarity` 支撑

2. **词级对照层面**
   - 标题里出现了哪些关键词
   - 正文里出现了哪些关键词
   - 这一层主要由 `headline TF` 和 `body TF` 分别支撑

所以，UCL 不是“只判断 related/unrelated”，而是：

> 先用一个很强的浅层相关性信号帮助判断是否 related，再利用 headline/body 的词级差异去补充判断具体 stance。

---

## 2. 为什么它对 related/unrelated 特别有效

如果标题和正文完全不相关，那么通常会出现：

- 标题关键词和正文关键词几乎不重合
- TF-IDF cosine 相似度接近 0

例如：

```text
Headline: Apple Watch uses Samsung processor
Body: Heavy flooding in Gaza forces families to leave their homes
```

在这种情况下：

- `headline TF` 和 `body TF` 的激活位置差异很大
- cosine similarity 很低

因此模型很容易学到这类样本对应 `unrelated`。

这也是为什么 UCL 这套结构通常会对 `related vs unrelated` 判断特别有帮助。

---

## 3. 为什么它又不只是 related/unrelated

如果两个文本已经是 related，它们仍然可能属于：

- `agree`
- `disagree`
- `discuss`

这时只看“相似不相似”已经不够。

例如：

```text
Headline: Apple Watch uses Samsung processor
Body A: A report says Apple Watch is powered by a Samsung chip.
Body B: Apple denied the report that Samsung powers the Apple Watch.
```

这两个正文都与标题高度相关，因此：

- cosine 都可能很高

但它们的 stance 明显不同：

- Body A 更像 `agree`
- Body B 更像 `disagree`

UCL 在这里能起作用，不是因为它“理解了语义”，而是因为：

- `headline TF` 保留了标题关键词
- `body TF` 保留了正文关键词
- 模型可以学习像 `deny / false / hoax / not` 这类反驳线索

因此，UCL 的相关性特征主要解决“是否 related”，而词级特征开始帮助它区分 “related 内部的哪一种 stance”。

---

## 4. 但它对细粒度 stance 的能力是有限的

这里必须明确一个现实限制：

> UCL 仍然是一个以 bag-of-words 为核心的浅层模型。

它能利用词重合、关键词共现、显式否定词来区分 stance，但它不真正理解句子语义。

例如下面这种情况，词面可能很像，但语义极性相反：

```text
我认为苹果难吃
我认为苹果好吃
```

或者英文里：

```text
Headline: Apple is safe
Body: Apple poses serious risks
```

如果正文没有使用非常显式的否定词，而是换了另一种表达方式，UCL 这种方法就可能不够强。

所以更准确的判断是：

1. UCL 对 `related/unrelated` 很强
2. UCL 对 `agree/disagree/discuss` 也有帮助
3. 但它在细粒度语义对立上的能力有限

---

## 5. 这正是它“适合复现、也值得改进”的原因

UCL 之所以适合作为 Stage 2 复现对象，是因为它同时满足两点：

1. **它足够强**
   - 不是一个随便写的 baseline
   - 它确实是比赛 top-3 方法

2. **它足够可解释**
   - 可以清楚讲明白“为什么它有效”
   - 可以把效果拆解成相似度信号和词级信号

也正因为它是浅层且结构化的方法，所以它天然给后续改进留下空间：

- 如果想增强 `agree/disagree/discuss` 的细粒度语义判断
- 就需要更强的上下文编码或两阶段判断机制

这正好为后续 Transformer 或 hybrid model 提供了动机。

---

## 6. 对后续优化的直接启发

从方法理解上，UCL 给后续改进至少提供了四个明确启发。

### 6.1 保留“标题和正文分开建模”是有价值的

Stage 1 的简单 baseline 采用的是：

```text
Headline [SEP] Body
```

这种单串接表示很方便，但会弱化一个重要结构：

- 哪些词来自标题
- 哪些词来自正文

UCL 说明：

> 即使不用复杂深度模型，只要显式保留 headline 和 body 的结构分离，也可能带来收益。

这意味着后续更强模型也应认真考虑：

- separate encoding
- cross interaction
- two-tower / two-stage 结构

而不是默认把它们拼成一个长文本就结束。

### 6.2 related/unrelated 与 stance subtype 可能本来就不是同一难度层级

UCL 的结构天然暗示：

- “是否相关” 和 “相关后属于 agree/disagree/discuss 哪一类”
- 可能本来就是两个不同难度层级的问题

这会自然支持后续 two-stage 思路：

1. first stage: related vs unrelated
2. second stage: agree vs disagree vs discuss

### 6.3 否定词和反驳词是不能随便丢掉的

UCL 自定义 stopword 列表保留了：

- `no`
- `nor`
- `not`

这背后的方法含义很明确：

> 对 stance detection 而言，negation 词不是噪声，而是高价值信号。

这会直接影响后续：

- tokenization
- stopword 处理
- feature engineering
- error analysis

### 6.4 仅靠词面相似度不足以解决全部 stance 问题

UCL 的强点在于它把相关性建模得很干净，但它的弱点也同样清楚：

- 对 paraphrase、隐式否定、复杂语义反转不够敏感

这正是后续使用 Transformer、cross-encoder 或 feature fusion 的主要动机之一。

---

## 7. 汇报时可直接使用的说法

可以用下面这段中文思路来解释 UCL 的意义：

> UCL 不是把标题和正文简单拼接后交给一个传统分类器，而是显式把任务拆成两个层面：一方面用 headline-body 的 TF-IDF cosine similarity 建模“是否相关”，另一方面分别保留标题和正文的 TF 表示，让模型还能利用词级差异去判断 agree、disagree 和 discuss。这样的方法对 related/unrelated 特别有效，同时也能在一定程度上帮助细粒度 stance 判断，但由于它本质上还是 bag-of-words 模型，所以对深层语义对立的建模能力有限。这也正是它既值得复现、又值得继续改进的原因。

也可以用下面这段英文版：

> The UCL system does not simply concatenate the headline and body into one document. Instead, it explicitly separates the task into two levels: a coarse relatedness signal captured by headline-body TF-IDF cosine similarity, and lexical stance cues captured by separate headline and body TF vectors. This makes the method particularly effective for related/unrelated discrimination, while still providing some support for distinguishing agree, disagree, and discuss. However, because the model is still largely bag-of-words based, its fine-grained semantic reasoning ability remains limited, which motivates stronger follow-up models.

---

## 8. 当前应避免的误解

在后续实现和汇报中，建议避免以下说法：

1. “UCL 只是做文本相似度匹配”
   - 不准确，它还显式保留了 headline 和 body 的词级表示

2. “UCL 只能判断 related/unrelated”
   - 不准确，它也在做四分类，只是对 related/unrelated 的帮助更明显

3. “如果关键词很像，就一定分不出 agree/disagree”
   - 过于绝对
   - 如果出现了显式否定词、反驳词，UCL 仍然可能分得开

4. “UCL 已经足够解决 stance detection”
   - 不准确
   - 它是强 baseline / top-3 方法，但仍然存在明显的语义建模上限

---

## 9. 对 Stage 2 与后续阶段的意义

因此，当前最合理的项目叙事应该是：

1. Stage 1：完成传统 baseline 与官方评估闭环
2. Stage 2：复现一个结构清晰、成绩强、可解释的 top-3 方法
3. Stage 3：基于 UCL 暴露出的局限，设计更强的语义模型或 two-stage 模型

换句话说，UCL 的价值不仅在于“它是一个必须复现的 top-3 系统”，还在于：

> 它帮助我们把这个任务拆清楚，并明确告诉我们下一步应该增强什么能力。
