# QFSD v0.7：Language-Focused Hierarchical Experts（LFHE）

## 1. 触发依据

v0.6 对 MOSI aligned 的六组 exposed-test 候选进行了逐 epoch 前沿扫描。全局最优仍为 QFSD Anchor 的第 9 个 epoch：

- MAE：0.7135；
- Corr：0.7922；
- Acc-7：46.50%；
- Acc-2：84.76%；
- F1：84.78%。

该 epoch 对 TSD aligned MOSI 的四个目标均未通过，且六个候选在全部已扫描 epoch 中连单项阈值也未曾跨越。因此，继续修改 checkpoint 评分函数不能恢复性能；v0.7 转向表示交互和预测结构。

## 2. 设计边界

v0.7 保留 QFSD 的角色与共享范围组织：Global Shared、Pairwise Shared、Private Affective、Nuisance Residual。原始 Nuisance 序列仍不进入情感交互或预测内容。为隔离性能恢复变量，当前六个候选继续关闭 MBSA 与 NGRF，仅使用 content-only affective fusion。

v0.7 吸收三个已公开、可兼容的思想，但不复制其完整模型：

1. **DLF 式语言中心交互**：语言作为 Query，音频和视觉仅向语言提供定向补充；
2. **EMOE 式样本级专家路由**：多个预测分支保留独立预测能力，Router 根据输入产生样本级权重；
3. **QFSD 角色约束**：交互发生在已分配的情感因子上，而不是绕过因子化直接拼接全部原始模态。

## 3. 源感知情感序列

每个模态先将自身四类情感信息投影成一个源感知序列：

\[
R_m = \operatorname{Proj}_m\left([C_m;S_{mn_1}^{(m)};S_{mn_2}^{(m)};P_m]\right).
\]

语言序列还可保留编码后的原始语言语义锚点：

\[
R_L = \operatorname{Proj}_L\left([H_L;C_L;S_{LA}^{(L)};S_{LV}^{(L)};P_L]\right).
\]

Pairwise directional views在源模态的有效长度上切分，避免把另一来源的 token 错归入当前模态。

## 4. Language-Focused Attractor

语言先经过自注意力得到上下文序列 \(\bar R_L\)。随后分别执行：

\[
R_{A\rightarrow L}=\operatorname{CrossAttn}(Q=\bar R_L,K=R_A,V=R_A),
\]

\[
R_{V\rightarrow L}=\operatorname{CrossAttn}(Q=\bar R_L,K=R_V,V=R_V).
\]

样本级门控控制非语言增量：

\[
g_A=\sigma(f_A([\rho(\bar R_L);\rho(R_A)])),\qquad
\tilde R_{A\rightarrow L}=\bar R_L+g_A(R_{A\rightarrow L}-\bar R_L),
\]

视觉路径同理。这里 \(\rho\) 为 masked pooling。

## 5. 七个层级专家

LFHE保留七个分支：

1. `language`：语言自语义；
2. `audio_to_language`：A→L 增强；
3. `vision_to_language`：V→L 增强；
4. `global`：Global Shared 汇总；
5. `pair`：三个 Pairwise Shared 汇总；
6. `private`：三个 Private Affective 汇总；
7. `fused`：原 QFSD affective factor fusion。

每个分支输出特征 \(z_k\) 和预测 \(\hat y_k\)。七个特征拼接后形成 DLF-style hierarchical concatenation prediction \(\hat y_{cat}\)。

## 6. 误差监督 Router

Router 在推理时只读取特征和 detached 分支预测，输出：

\[
q=\operatorname{softmax}(G([z_1,\ldots,z_7;\operatorname{sg}(\hat y_1),\ldots,\operatorname{sg}(\hat y_7)])/\tau).
\]

训练时以 detached 绝对误差构造相对目标：

\[
e_k=|y-\operatorname{sg}(\hat y_k)|,
\qquad
r_k=\operatorname{softmax}(-e_k/\tau_r),
\]

\[
\mathcal L_{router}=D_{KL}(\operatorname{sg}(r)\|q).
\]

最终预测在拼接专家与 Router 混合之间做样本级插值：

\[
\hat y=\hat y_{cat}+g_e\left(\sum_kq_k\hat y_k-\hat y_{cat}\right).
\]

## 7. 边界辅助

候选可选用累计序数头和正负二分类头。序数期望用于改善 Acc-7；二分类修正只在预测靠近零点时生效，避免大幅改变远离边界的连续回归值。`bounded_huber` 候选还使用 \([-3,3]\) 软范围约束。

## 8. 六个候选

`configs/oracle_exposed_v07/` 包含：

- `mosi_lfhe_base.yaml`：七专家基础模型；
- `mosi_lfhe_boundary.yaml`：加强序数与正负边界；
- `mosi_lfhe_language_prior.yaml`：提高语言及 A/V→L 专家先验；
- `mosi_lfhe_soft_router.yaml`：更软、更高熵的 Router；
- `mosi_lfhe_independent_sai.yaml`：恢复九路独立 SAI 作为容量对照；
- `mosi_lfhe_bounded_huber.yaml`：Huber、边界辅助和软范围约束。

所有候选都按 TSD 四指标 normalized target deficit 保存 exposed-test checkpoint。

## 9. 协议警告

`paratera/23_run_mosi_aligned_lfhe_oracle.sh` 在每个 epoch 读取官方 MOSI test split，并允许 test 指标决定 checkpoint、scheduler 和 early stopping。其用途是恢复旧实现能力上限，不是干净 holdout 实验。所有 run 均保留：

`EXPOSED_TEST_PROTOCOL_NOT_FOR_CLEAN_COMPARISON.txt`

任何论文、开源说明或结果表都必须标记为 `single-seed exposed-test oracle`，不得描述为 untouched-test 结果。
