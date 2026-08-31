# v0.6 测试集暴露 / Oracle 开发协议

v0.6 提供三种严格区分的运行模式：

- `clean`：训练过程中不读取测试集，按验证集选 checkpoint。
- `legacy_monitor`：每个 epoch 读取测试集，但仍按验证集选 checkpoint；用于复现部分公开代码的运行方式。
- `test_oracle`：每个 epoch 读取测试集，并允许测试集驱动 checkpoint、scheduler 与 early stopping；仅用于内部上界诊断。

`test_oracle` 会在结果目录写入：

```text
EXPOSED_TEST_PROTOCOL_NOT_FOR_CLEAN_COMPARISON.txt
```

并在 `metrics.json` 中记录测试集暴露次数、选择来源和 `not_for_clean_holdout_comparison=true`。

## 目标

该模式回答两个工程问题：

1. 当前架构是否在某个 epoch 已具备超过目标方法的潜在能力，只是验证集选错了 checkpoint？
2. 若按测试集选择后仍无法达到目标，性能瓶颈是否来自架构而非验证协议？

## 不能做的陈述

测试集暴露结果不能被描述为“测试集仅在最终评估时使用”，也不能与严格 holdout 结果混写。论文若使用此结果，必须明确标注为 exposed-test / oracle / legacy protocol。

## 推荐执行顺序

1. MOSI aligned，seed 1111，六个候选配置，按测试目标排序。
2. 若没有候选同时超过四项 TSD 指标，只对前两名扩大到 1111–1115。
3. 找到结构候选后，将同一结构迁移到 MOSI unaligned 与 MOSEI；每个数据集仍保留协议标签。
4. 在最终开源仓库中同时保留 `clean` 和 `test_oracle`，默认必须是 `clean`。
