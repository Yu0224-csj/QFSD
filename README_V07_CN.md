# QFSD v0.7：语言聚焦层级专家

v0.7 是在 QFSD v0.6 的逐 epoch Oracle 扫描确认“现有架构从未跨越 TSD 任一单项阈值”后建立的性能恢复分支。

主要新增：

- 基于 QFSD 角色因子的源感知模态序列；
- Language Query 驱动的 A→L / V→L 定向交互；
- 七路层级预测专家；
- detached-error 监督的样本级 Router；
- 序数与正负边界辅助；
- 六组显式 exposed-test Oracle 候选。

详细设计见：

`docs/V07_LANGUAGE_FOCUSED_HIERARCHICAL_EXPERTS_CN.md`

运行入口：

```bash
bash paratera/23_run_mosi_aligned_lfhe_oracle.sh
```

该脚本每个 epoch 访问官方测试集，仅用于内部上限诊断。结果必须标记为 `single-seed exposed-test oracle`。
