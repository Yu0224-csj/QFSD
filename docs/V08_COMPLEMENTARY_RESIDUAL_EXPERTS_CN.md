# v0.8 设计说明：从同质完整专家到互补残差专家

## 1. 诊断结论

v0.7 的八路预测（最终输出及七个分支）相关系数约为 0.988–0.999。
Router 熵接近最大熵，等效激活专家数接近全部七个；top-1 匹配真实
最低误差专家的比例接近随机选择。由此可见，问题不是简单的 Router
温度，而是所有分支都被同一个完整标签损失推向了同一种函数。

逐样本标签 Oracle 很强，但固定凸组合只带来有限改善。这意味着：

- 小的分支差异在部分样本上有价值；
- 这些差异尚未被训练成可预测的功能分工；
- 逐样本 Oracle 也包含不可学习的标签噪声上界，不能直接当作可实现
  性能。

## 2. 功能分工

语言是 MOSI 的稳定主路径。v0.8 让语言预测完整标签，其他分支预测
语言残差。这样，非语言与因子分支的优化目标不再是复制语言，而是
解释语言预测误差。

## 3. 稀疏效用路由

Router 为七个候选打分：语言原预测以及六个单残差修正候选。训练时
根据 detached 候选误差构造 soft target，并使用 best-candidate 交叉熵
强化排序。前向采用 top-k；训练采用 straight-through top-k，使输出
保持稀疏，同时保留 utility logits 的梯度。

## 4. A→L / V→L 门控

v0.7 的 A→L、V→L 门控没有与实际增益绑定。v0.8 直接用候选相对
语言基线的绝对误差改善构造软效用目标：

\[
t_k=\sigma((|y-\widehat y_L|-|y-\widehat y_k|)/\tau_u).
\]

门控以 BCE 拟合该目标。

## 5. 六个候选

- `all_top2`：完整七动作、top-2；
- `sharp_top1`：更尖锐的单动作选择；
- `language_pair`：仅语言与 Pairwise，针对细粒度分类；
- `pair_private_fused`：依据 v0.7 MAE stacking 的主要分支；
- `boundary`：强化 ordinal 与 sign correction；
- `utility_strong`：更强 best-action/utility 监督。

## 6. 失败判据

若 Router top-1 匹配率仍接近随机、utility regret 未显著下降，说明
当前特征不足以预测哪个残差有用；下一步应进行两阶段专家预训练或
显式冲突/可靠性表征，而不是继续调 Router 温度。

若 Router 改善但 Acc-2/F1 仍低，则问题在连续输出到符号边界的决策
层，需要独立 sign head 或 calibrated magnitude-sign decomposition。
