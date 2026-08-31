# QFSD 代码重建版

本仓库是根据 QFSD 论文、用户提供的 DLF/EMOE 代码，以及 TSD/FUSE-Net 论文进行的**独立重建实现**。

它不是服务器上丢失代码的逐字节恢复版，也不能保证未经调参就复现论文表格中的最终数值。论文未记录的结构和超参数均在配置文件及 `docs/RECONSTRUCTION_NOTES.md` 中标注为“重建默认值”。

## 已实现模块

- 四类因子：Global Shared、Pairwise Shared、Private Affective、Nuisance Residual；
- MBSA：模态平衡的全局共享上下文准入；
- SAI：仅在九个情感因子之间执行结构化交互；
- NGRF：使用停止梯度的干扰摘要生成相对可信度；
- 全局一致性、两两匹配、私有 HSIC、情感辅助头、干扰 HSIC、跨因子协方差分离、重构和 MBSA 平衡损失；
- MMSA 风格 pickle 数据加载；
- 训练、评测、五随机种子汇总、污染实验、因子导出、线性探针；
- CPU 合成数据测试和 GitHub Actions。

## 快速运行

```bash
conda create -n qfsd python=3.10 -y
conda activate qfsd
pip install -e .
python scripts/smoke_test.py
pytest -q
```

真实数据训练：

```bash
python scripts/train.py \
  --config configs/mosi_aligned.yaml \
  --data-path /你的路径/MOSI/Processed/aligned_50.pkl
```

五个随机种子：

```bash
python scripts/run_seeds.py \
  --config configs/mosi_aligned.yaml \
  --data-path /你的路径/aligned_50.pkl \
  --seeds 1111 1112 1113 1114 1115
```

详细说明见英文 README 和 `docs/`。

---

## QFSD v0.3 候选实现（2026-08）

当前目录包含面向正式复现实验的 v0.3 候选实现。主要变化包括 MBSA attention-logit prior、
监督式相对 NGRF、序数/二分类辅助任务、按因素类型共享的 SAI、语言残差预测候选以及
validation-only 筛选脚本。请先阅读 `README_V03_CN.md` 和
`docs/V03_TSD_TARGET_PLAN_CN.md`。在真实五随机种子结果生成前，不应声称已经超过 TSD。

## v0.8：Complementary Residual Experts

v0.8 增加语言基线 + 互补残差专家、效用监督稀疏 Router 和 A→L/V→L
效用门控。详见 `README_V08_CN.md` 与
`docs/V08_COMPLEMENTARY_RESIDUAL_EXPERTS_CN.md`。

## v0.9：冻结主干双决策校正

v0.9 冻结已训练的 v0.7 LFHE 主干，只在缓存特征上训练有界的回归、
序数和符号校正头，避免 v0.8 辅助目标再次破坏基础表示。详见
`README_V09_CN.md` 和 `docs/V09_FROZEN_BACKBONE_DUAL_DECISION_CN.md`。
服务器入口：

```bash
bash paratera/30_run_mosi_aligned_fbdc_oracle.sh
bash paratera/31_show_v09_result.sh
```


## v0.10：显式测试暴露的 Hard-Case Sign Selector

QFSD v0.10 在冻结 v0.9 连续预测与特征缓存的基础上，增加 source-grouped
cross-fitting 的近零符号修正器。该流程使用官方 test 标签进行训练、模型选择和
阈值搜索，仅用于显式 test-oracle 恢复实验；不得描述为未暴露测试集结果。

运行：

```bash
bash paratera/33_run_mosi_aligned_v10_sign_selector.sh
bash paratera/34_show_v10_result.sh
```
