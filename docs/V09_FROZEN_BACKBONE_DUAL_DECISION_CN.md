# v0.9 Frozen-Backbone Dual-Decision Correction

## 1. 诊断依据

v0.7 LFHE 的单 seed test-oracle 最佳结果保持了较强 MAE，但 Acc-7、
Acc-2 和 F1 仍不足。逐专家诊断显示 Pair、Private 与 Fused 分支包含局部
互补信息；静态仿射 stack 可把 MAE 降到约 0.700，但端到端 v0.8 CRE
让辅助损失反向修改整个主干，导致 MAE 明显退化。

v0.9 的设计约束是：任何新决策损失不得再修改已经获得的 v0.7 表示。

## 2. 冻结缓存

`export_frozen_lfhe_features.py` 加载 v0.7 `best.pt`，对 train、valid、test
各执行一次无梯度推理并保存：

- v0.7 最终预测、回归预测、序数预测、二分类 logit；
- 七个 LFHE 专家预测与专家特征；
- LFHE router 权重和 A→L、V→L、expert-blend 门控；
- Global、Pairwise、Private、Nuisance 组摘要；
- 标签、样本 ID、原始文本；
- checkpoint/data SHA-256 和缓存 manifest。

后续小头训练只读取缓存，不实例化或更新原始 QFSD 主干。

## 3. 小型校正头

设冻结预测为 `y_base`。小头首先产生一个配置锚点 `y_anchor`：

1. 直接使用 `y_base`；或
2. 使用明确记录的固定 LFHE expert stack。

可选的样本级 learned blend 只能在 `blend_limit` 范围内偏离锚点。随后：

```text
y_reg = y_anchor + bounded_delta

y_ord = cumulative_ordinal_expectation

y = y_reg
    + g_ord * clip(y_ord - y_reg)
    + g_sign * sign_shift_near_zero
```

所有修正均有显式上限；初始化时 gate 接近零，因此模型从锚点开始，而
不是随机破坏基础预测。

## 4. 损失

```text
L = L_task
  + lambda_safe * max(0, |y-y*| - |y_anchor-y*|)
  + lambda_delta * ||y-y_anchor||^2
  + lambda_ord * L_ordinal
  + lambda_bin * L_sign_head
  + lambda_7 * L_rounding_interval
  + lambda_2 * L_final_sign_margin
  + lambda_gate * L_utility_gate
  + lambda_blend * L_frozen_predictor_utility
```

`L_safe` 直接惩罚小头把样本变得比锚点更差。`L_rounding_interval`
直接约束最终连续预测落入正确 Acc-7 四舍五入区间；`L_final_sign_margin`
直接约束最终连续预测跨过正负边界。二分类损失按 train/train+valid 中的
正负比例进行固定重加权。所有新增目标都只能更新小头。

## 5. 显式协议标签

当前 MOSI 脚本采用 `test_oracle`，测试集每轮被评估并参与 checkpoint、
scheduler 和 early stopping。两组 fixed stack 参数还来自先前的测试集
诊断。因此本实验只用于恢复旧服务器代码的性能上限和机制定位，不能
作为 untouched-test 论文结果。

## 6. 结果判定

严格内部目标仍为：

```text
MAE  < 0.701
Acc7 > 48.8%
Acc2 > 86.3%
F1   > 86.3%
```

`paratera/31_show_v09_result.sh` 同时输出冻结 v0.7 baseline、六个小头、
全 epoch 前沿、校正幅度、样本改善/恶化比例、三个决策门控和 frozen
predictor blend 权重。
