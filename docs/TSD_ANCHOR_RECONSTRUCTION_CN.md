# TSD Anchor：重建边界与实验协议

## 目的

当前 QFSD v0.3 的严格五随机种子结果未达到 TSD。继续在四因子、MBSA 和 NGRF 上叠加复杂度无法判断问题来自基础三子空间能力还是新增模块。因此 v0.4 先建立独立的 **TSD Anchor**：只实现 Common、Submodally Shared、Private、Decoupling Supervisor、结构损失和 SACA。

## 论文明确支持的实现

TSD 论文明确给出：

1. 文本使用预训练 BERT，音频与视觉使用独立 TCN，并通过模态特定线性投影进入统一维度。
2. Common Encoder 为跨模态共享的两层全连接网络，使用 GELU 和 LayerNorm。
3. 每个模态对共享一套 Submodally Shared Encoder，为一层全连接加 Sigmoid。
4. 每个模态使用独立 Private Encoder，为一层全连接加 Sigmoid。
5. Decoupling Supervisor 区分 Common、Sub-Shared 与 Private。
6. 结构损失为 `L_com + λ1 L_pair + λ2 L_pri + λ3 L_ort + λ4 L_sup`；Private 使用线性核 HSIC。
7. SACA 先对子空间自注意力，再按照论文定义的上下文集合做跨子空间注意力，最后对 9 个子空间自适应门控。
8. 回归任务使用 MSE。论文报告 Adam、batch size 16、学习率 `1e-4`、weight decay `1e-5`、最多 50 epochs、validation early stopping、5 seeds。

## 论文没有公开的信息

公开论文和检索结果未提供官方代码，也没有给出以下关键值：

- 统一隐藏维度；
- SACA 头数和层数；
- TCN 具体层数、dilation 与 padding；
- dropout；
- `λ1–λ4`；
- gating MLP 结构；
- 公式 (21) 中不同序列长度子空间在加权求和前的具体 pooling；
- early-stopping patience 与具体 seed。

因此本仓库不能声称是官方 TSD 代码。它是根据论文完成的 clean-room anchor，并把所有未披露项配置化。

## 本实现对未闭合部分的处理

- Pairwise 两端沿时间拼接；aligned MOSI 中两端长度相同。
- SACA 后对各子空间做 masked mean pooling；pairwise factor 使用两端均衡平均。aligned 场景下这与对拼接序列整体平均等价。
- gating network 读取 9 个 pooled subspace 的拼接并输出 9 个 softmax 权重，对应论文 `g_k(F_S)`。
- Orthogonality 对有效 token 的交叉 Gram 矩阵求平方惩罚，并按有效长度归一化，以避免损失量纲随序列长度爆炸。
- Supervisor 使用共享三分类 MLP，对 Common、Sub-Shared、Private 计算交叉熵。

## 配置

- `mosi_paper128_mse.yaml`：较小隐藏维度的论文型实现。
- `mosi_paper256_mse.yaml`：256/8-head 候选；该宽度来自 EMOE 公开 MOSI 配置，不是 TSD 论文披露值。
- `mosi_stable256_mse.yaml`：更低 BERT 学习率和适中梯度累积。
- `mosi_emoe256_mse.yaml`：借用 EMOE 公开训练习惯的工程候选。
- `mosi_emoe256_l1.yaml`：L1 控制组；不属于论文忠实实现。

候选选择必须只使用 validation。最终配置冻结后才能运行五随机种子 test。

## 通过门槛

TSD Anchor 的第一阶段门槛不是立刻复制论文的 0.701，而是：

1. 严格复现；
2. test MAE 至少进入 `0.70–0.72` 区间；
3. Acc-7 至少进入 `46.5–49` 区间；
4. `w/o Sub-Shared`、`w/o Supervisor`、`w/o SACA` 的方向与论文一致；
5. 三子空间权重不出现单一路径退化。

达到这一门槛后，才能在同一主干上逐步加入 Nuisance、MBSA 和 NGRF。未达到前，不应继续扩展完整 QFSD。
