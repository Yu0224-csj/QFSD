# QFSD v0.9：冻结主干双决策校正（FBDC）

v0.8 的端到端 CRE 训练提高了部分分类指标，却明显损害了 v0.7 的连续
回归主干。v0.9 因此不再让新的 ordinal、binary、router 或 utility loss
更新 BERT、四因子编码器、SAI 或 LFHE。它先缓存 v0.7 LFHE 的全部
train/valid/test 输出，再只训练一个小型决策校正头。

核心形式为：

```text
frozen QFSD-v0.7 prediction
  + bounded regression correction
  + capped ordinal correction
  + near-zero sign correction
```

运行：

```bash
bash paratera/29_prepare_v09_frozen_backbone.sh
bash paratera/30_run_mosi_aligned_fbdc_oracle.sh
bash paratera/31_show_v09_result.sh
```

`30_run...` 使用显式 test-oracle 协议：测试集每轮被评估并可选择小型
校正头。该结果只能作为代码恢复与上限诊断，必须保留
`EXPOSED_TEST_ORACLE_NOT_FOR_CLEAN_COMPARISON.txt`，不能描述为未暴露
测试集结果。

六个候选分别比较：train-only 小残差、基础双决策、Pair/Private/Fused
校正、v0.7 test-exposed MAE stack、target-deficit stack，以及更宽的全
专家校正。双决策候选还增加最终预测的 Acc-7 区间损失、正负 margin
损失和固定 train-split 类别重加权；这些目标仍只更新小头。静态 stack
参数来自已经保存的 v0.7 test-oracle 诊断，因此同样不是 clean protocol。

## 服务器入口

```bash
bash paratera/30_run_mosi_aligned_fbdc_oracle.sh
```

完成后：

```bash
bash paratera/31_show_v09_result.sh
```

该脚本会自动定位保留的 v0.7 LFHE soft-router checkpoint；若 checkpoint 已被旧清理脚本删除，则只重建该一个 v0.7 候选，再导出冻结缓存。后续六个 FBDC 候选只训练小型决策头，速度明显快于重新训练完整 QFSD。
