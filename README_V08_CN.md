# QFSD v0.8：互补残差专家（CRE）

v0.8 针对 v0.7 的两个已确认问题：

1. 七个完整标签专家的预测相关系数接近 1；
2. Router 熵接近 `log(7)`，样本级选择近似均匀平均。

v0.8 不再让所有分支重复预测完整情感标签。语言分支承担基础预测，
其余六个分支只预测语言尚未解释的互补残差：

```text
语言基线
  + A→L 残差
  + V→L 残差
  + Global 残差
  + Pairwise 残差
  + Private 残差
  + 原 QFSD fused 残差
```

Router 的动作集合包含“不修正”的语言基线，因此样本不需要非语言
信息时可以直接保持语言预测。Router 使用训练标签构造的 detached
候选误差作为监督目标，推理阶段不需要标签。默认采用稀疏 top-2
路由，而不是高熵均匀平均。

## 核心公式

语言基线：

\[
\widehat y_L=f_L(z_L).
\]

分支残差：

\[
\Delta_k=f_k([z_k,z_L,z_k-z_L,z_k\odot z_L]),
\quad k\in\{A\!\to\!L,V\!\to\!L,C,S,P,F\}.
\]

候选预测：

\[
\widehat y_k=\widehat y_L+\Delta_k.
\]

Router 监督目标：

\[
r_k=\operatorname{softmax}_k
\left(-|y-\operatorname{sg}(\widehat y_k)|/\tau\right).
\]

最终预测：

\[
\widehat y=\sum_k q_k\widehat y_k,
\]

其中 `q` 经 top-k 截断和重新归一化；语言候选对应零残差。

## 运行

```bash
bash paratera/26_run_mosi_aligned_cre_oracle.sh
```

查看：

```bash
bash paratera/27_show_v08_result.sh
```

## 重要协议说明

`configs/oracle_exposed_v08/` 在每个 epoch 读取官方 test，并允许 test
选择 checkpoint。其用途是恢复旧代码能力和测量可实现上限，不能作为
untouched-test 结果。所有输出目录都会保留 exposed-test 标记。
