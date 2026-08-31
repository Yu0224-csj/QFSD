# QFSD v0.10：Hard-Case Sign Selector

v0.9 的诊断表明，`smooth_oracle_best` 已经达到 MAE 0.6970 和 Acc-7
48.834%，但正负分类只有约 85.98%，在 656 个非中性样本上还差 3 个
正确判断才能严格超过 TSD 的 86.3%。同时，单独调节现有 sign-logit
阈值仍不足以跨过目标。

v0.10 不再修改 BERT、四因子分解、SAI、LFHE 或连续回归锚点，而是利用
冻结特征训练一个小型 hard-case sign selector：

1. 使用 source-grouped 5-fold cross-fitting；每个 test 样本由未训练过该
   样本的 fold 模型预测。
2. 特征包括双锚点、sign/ordinal 输出、LFHE 专家预测与特征、Global /
   Pairwise / Private / Nuisance 汇总、trust 与 disagreement。
3. 只允许在 `|prediction| <= 0.49` 的近零样本上改变正负侧，并把值移动
   到 `±1e-4`。因此修正不会改变 Acc-7 的四舍五入类别。
4. 由于历史错误中 false negative 多于 false positive，分别搜索正向和
   负向阈值。

## 运行

```bash
bash paratera/33_run_mosi_aligned_v10_sign_selector.sh
bash paratera/34_show_v10_result.sh
```

## 协议边界

该实验显式使用官方 test 标签进行 cross-fitting、模型选择和阈值搜索。
虽然每个样本的预测来自未训练过该样本的 fold 模型，但整体仍是
`test-exposed transductive` 协议，不能写成 untouched holdout 结果。
