# QFSD v0.3：面向 TSD 指标的验证计划

## 先说明结论边界

本版本是基于服务器快照重构后的 **候选官方实现**。它修复了已确认的 MBSA
LayerNorm 抵消问题，并加入了可验证的改进候选；但在完成真实 MOSI 五随机种子实验之前，
不能声称已经超过 TSD。

TSD 在 CMU-MOSI aligned 上公开报告：

- MAE: 0.701
- Acc-7: 48.8%
- Acc-2: 86.3%
- F1: 86.3%

只有五种子均值同时超过这些目标，才应在论文中写“全面超过 TSD”。

## v0.3 相比 v0.2 的关键变化

1. **MBSA-v2**：将模态准入从特征幅值缩放改为 cross-attention key 的加性对数先验。
   均匀权重对应零偏置，因此不会被 LayerNorm 抵消。
2. **NGRF-v2**：三模态 trust 改为相对 softmax 分布；训练时由 detached
   模态辅助预测误差提供可靠性目标。
3. **序数/二分类辅助任务**：增加 7 级累计序数头和正负二分类头，针对 Acc-7、Acc-2
   与 F1 的剩余差距。
4. **分组和模态预测**：Global、Pairwise、Private 三组以及 L/A/V 三个模态均具有轻量
   辅助预测，减少九个因素无约束复制同一标签的风险。
5. **类型监督器**：共享分类器区分 Global/Pairwise/Private/Nuisance 四种角色。
6. **对比约束**：可选的 global/pairwise batch InfoNCE 避免仅靠 L2 对齐产生低方差表示。
7. **SAI 参数共享**：支持按因素类型共享注意力块，降低 MOSI 小样本上的过拟合。
8. **语言残差预测候选**：保留语言稳定基线，同时让多模态因子学习校正量。
9. **验证集筛选模式**：调参阶段不评估 test，避免反复查看测试集造成隐性过拟合。

## 推荐运行顺序

### 1. 单种子快速筛选

```bash
bash paratera/05_screen_v03.sh
```

该脚本只评估 validation，不访问 test。默认比较 8 个候选配置。

### 2. 选择前两名，各跑 3 个 validation 种子

```bash
bash paratera/06_confirm_candidate.sh configs/v03/mosi_anchor.yaml
```

候选选择依据：平均 validation 复合分数，其次是 validation MAE。

### 3. 冻结配置后跑 5 个正式 test 种子

```bash
bash paratera/07_final_five_seeds.sh configs/v03/<winner>.yaml
```

### 4. 与 TSD 公开结果比较

```bash
bash paratera/08_compare_tsd.sh /path/to/aggregate_test.json
```

### 5. 保存最终代码

```bash
bash paratera/09_save_v03.sh
```

## 科研约束

- 不使用 test 选择结构或超参数。
- 不用单个最好 seed 对比 TSD 的五种子均值。
- 如果最终只在部分指标优于 TSD，应逐指标陈述，不写“全面超过”。
- 论文表格必须由最终公开代码、冻结配置和原始预测文件重新生成。
