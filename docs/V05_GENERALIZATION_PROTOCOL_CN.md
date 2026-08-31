# QFSD v0.5：面向验证—测试分布差异的泛化协议

## 1. 目标

v0.5 不以测试集指标作为超参数搜索信号。它针对 MOSI/MOSEI 官方验证集与测试集分布差异较大的问题，引入：

1. **按源视频分组的 train+valid 交叉验证**：同一源视频的片段不会同时进入一个 fold 的训练与验证。
2. **Top-K checkpoint 参数平均**：只在 fold 内部根据验证 MAE 决定是否采用参数平均，降低单一 epoch 波动。
3. **OOF 仿射校准**：仅用 out-of-fold 预测拟合正斜率仿射映射；只有 OOF MAE 至少改善预设阈值，且 OOF Acc-7、Acc-2、F1 各自下降不超过 0.5 个百分点时才启用。
4. **测试集一次性评估**：默认数据审计仅查看 train/valid；所有 fold、checkpoint 选择、校准参数写入 `PRE_TEST_FREEZE.json` 后，程序才首次实例化并评估 test split。
5. **严格确定性**：沿用 v0.4 的独立进程、固定 DataLoader、Math SDP、CUBLAS 配置与随机种子控制。

## 2. 重要协议边界

该协议将官方 train 与 valid 合并后做分组交叉验证，并以多个 fold 的测试预测平均作为最终输出。因此它是一个 **train+valid CV ensemble**，不是标准的“单模型 official train/valid early stopping”协议。

若用于论文：

- 必须明确标注为 CV ensemble；
- 不应与仅使用 official train 的基线作未经说明的直接排名；
- 主表若要求单模型同协议比较，应另行训练/蒸馏一个单模型版本；
- OOF 校准必须作为方法组成公开，不能只报告校准后的结果而隐藏原始结果。

## 3. 为什么不直接调测试集

反复根据测试结果修改结构、损失、epoch 或融合方式会造成测试泄漏。即使获得很高的单种子数值，也不能作为可信的泛化证据。v0.5 允许先用一个 base seed 做工程筛选，但所有选择都必须来自 train+valid 内部的 OOF 结果。

## 4. 输出

`metrics.json` 同时保存：

- OOF raw / calibrated 指标；
- affine slope / intercept；
- calibration 是否由 OOF 规则选中；
- 每个 fold 的验证和测试指标；
- test raw ensemble / calibrated ensemble / selected 指标。

`fold_manifest.json` 保存每个 fold 的样本索引与源视频分组，便于审计数据泄漏。

## 5. 推荐顺序

1. 先跑 MOSI base seed 1111；脚本会先审计 train/valid，不提前读取 test 标签；
2. 检查 OOF 与 test 的差距，以及 raw ensemble 与 calibrated ensemble；
3. 若有效，再用同一冻结配置跑 MOSEI；
4. 最后才考虑多 seed，或将 ensemble 蒸馏为单模型。
