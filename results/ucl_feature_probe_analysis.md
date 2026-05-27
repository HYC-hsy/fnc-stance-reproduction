# UCL Feature Probe Analysis

这份分析总结了 `scripts/05b_probe_ucl_features.py` 在本地 `train/dev` 上得到的关键结论。

对应原始日志文件：

- `results/logs/ucl_feature_probe.json`

---

## 1. Probe 设置

本次 probe 在真实 `train_split.csv` / `dev_split.csv` 上进行了四组对比：

1. `Linear + cosine`
2. `Linear - cosine`
3. `MLP + cosine`
4. `MLP - cosine`

其中：

- `+ cosine` 表示完整 UCL 特征：`headline TF + body TF + cosine`
- `- cosine` 表示去掉最后 1 维 cosine，只保留 `headline TF + body TF`

此外，还比较了两种 TF-IDF 词表范围：

1. `train-only vocab`
2. `train+eval vocab`

---

## 2. 主要结果表

| Setting | Official Score | Relative Score | Accuracy | Macro-F1 |
|---|---:|---:|---:|---:|
| Linear + cosine | 4013.75 | 88.3162 | 0.9301 | 0.7276 |
| Linear - cosine | 2360.50 | 51.9391 | 0.6491 | 0.3932 |
| MLP + cosine | 4153.00 | 91.3802 | 0.9480 | 0.8179 |
| MLP - cosine | 4126.50 | 90.7971 | 0.9436 | 0.8175 |

---

## 3. 结论一：cosine 对线性模型非常关键

`Linear + cosine` 相比 `Linear - cosine` 的提升为：

- official score: `+1653.25`
- relative score: `+36.38`
- accuracy: `+0.2810`
- macro-F1: `+0.3344`

这说明：

> 对于线性分类器，显式的 cosine similarity 特征几乎是决定性的。

如果没有 cosine，线性模型虽然仍然能看到 headline 和 body 的词级表示，但它很难自己稳定地抽象出“整体相关性”这一结构信息。

因此可以说：

> cosine 是线性版本 UCL 特征体系中的核心支柱。

---

## 4. 结论二：cosine 对 MLP 有帮助，但不再是决定性来源

`MLP + cosine` 相比 `MLP - cosine` 的提升为：

- official score: `+26.5`
- relative score: `+0.5831`
- accuracy: `+0.00443`
- macro-F1: `+0.00036`

这说明：

> 对 MLP 而言，cosine 仍然有帮助，但帮助幅度已经很小。

这不是说 cosine 没用，而是说明：

- 当模型具有非线性表达能力时
- `headline TF` 和 `body TF` 这两路分离表示本身已经足够强
- 模型能从它们的高维结构中学到大量 relatedness 和 stance 信息

因此更准确的说法是：

> cosine 是一个稳定的辅助信号，但在 MLP 中已不再是唯一关键来源。

---

## 5. 结论三：UCL 的强点不只是 cosine，而是“分离表示 + 非线性模型”

`MLP + cosine` 相比 `Linear + cosine` 的提升为：

- official score: `+139.25`
- relative score: `+3.064`
- accuracy: `+0.0179`
- macro-F1: `+0.0903`

这说明：

> 即使使用完全相同的 UCL 特征，MLP 仍然明显优于线性分类器。

所以，UCL 方法的优势不能简单归结为“加了一个 cosine 相似度分数”。

更完整的理解应当是：

1. headline 和 body 被显式分开表示
2. cosine 提供了一个直接的 relatedness 信号
3. MLP 则进一步学习两路特征之间的非线性交互

因此，UCL 的强点来自整个结构设计，而不是单个 feature。

---

## 6. 结论四：headline/body 的分离 TF 特征本身就很强

`MLP - cosine` 仍然取得了：

- official score: `4126.50`
- relative score: `90.7971`
- accuracy: `0.9436`
- macro-F1: `0.8175`

这个结果非常重要，因为它说明：

> 即使移除显式 cosine，只保留 `headline TF + body TF`，MLP 依然能达到很强的性能。

这表明：

- UCL 的成功并不只是因为“额外手工塞了一个相似度分数”
- 还因为它保留了 headline 和 body 的结构分离，让模型能直接学习两者的词级对应关系

这也支持了后续更强模型的一条设计原则：

> 标题和正文分开建模，本身就是有价值的。

---

## 7. 结论五：TF-IDF 词表范围会真实改变 cosine

本次 probe 比较了：

- `train-only TF-IDF vocab`
- `train+eval TF-IDF vocab`

dev 集上的 cosine 差异统计如下：

- mean absolute difference: `0.003691`
- median absolute difference: `0.000042`
- max absolute difference: `0.5343`
- changed > 0.001: `3472` examples
- changed > 0.01: `1261` examples

因此：

> 是否让 TF-IDF 词表看见 eval 文本，不是一个可忽略的小实现差异，而是会真实改变大量样本 cosine 值的设置。

这对 Stage 5 的官方 competition test 评估尤其重要，因为它直接关系到：

1. 正式无泄漏开发设置
2. 尽量贴近 UCL 原发布代码的对齐设置

后续必须将这两种口径明确区分。

---

## 8. 对方法理解的更新

在这次 probe 之后，对 UCL 方法的理解应更新为：

1. cosine 是一个非常强的相关性信号
2. 但它的作用高度依赖分类器能力
3. 线性模型非常依赖 cosine
4. MLP 即使没有 cosine，也能从 headline/body 两路 TF 中学到大量结构信息
5. 因此 UCL 的优势来自：
   - 分离的 headline/body 表示
   - 显式 relatedness 信号
   - 非线性分类器对交互模式的建模

换句话说：

> UCL 的强点不只是 “similarity matching”，而是 “structure-aware lexical representation + nonlinear interaction learning”。

---

## 9. 对汇报的直接价值

这次 probe 给汇报提供了三个可以直接讲的点：

1. UCL 不是单纯做文本拼接，而是显式保留 headline 和 body 的结构分离
2. cosine 对线性模型至关重要，但对 MLP 只是辅助信号，说明 UCL 的优势不只来自一个相似度分数
3. MLP 在同样 UCL 特征上显著优于线性分类器，说明非线性建模是该方法成功的重要组成部分

可以直接使用的表述：

> Our probe experiments show that the UCL system is not strong merely because it includes an explicit cosine similarity feature. Rather, its strength comes from combining structure-preserving headline/body representations with a nonlinear classifier. The cosine feature is crucial for linear models, but much less critical once a one-hidden-layer MLP is used, suggesting that the MLP can already learn substantial relatedness and stance information from the separated TF representations.

---

## 10. 对后续优化的启发

这次 probe 对后续阶段的启发主要有四点：

1. 标题和正文分开建模是值得保留的
2. relatedness 信号确实重要，但不一定必须以单一 cosine 特征出现
3. 非线性建模对 stance detection 很关键
4. 后续更强模型应重点增强：
   - 细粒度语义对立建模
   - 标题与正文交互
   - two-stage 或 hybrid 设计

因此，Stage 3 之后的改进模型不应简单退回“拼接文本 + 单塔分类”，而应认真保留 UCL 暴露出的结构优势。
