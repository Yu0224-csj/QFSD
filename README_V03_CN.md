# QFSD v0.3 候选实现

该目录基于 2026-08-28 保存的服务器代码快照继续开发。它不是已丢失旧服务器代码的逐字节恢复，
而是与最终论文重新对齐的候选官方实现。

## 服务器安装

```bash
source /root/shared-nvme/qfsd/envs/qfsd-py22/bin/activate
cd /root/shared-nvme/qfsd/code/QFSD_v03_Candidate
bash paratera/04_install_v03.sh
```

## 筛选、确认与最终实验

```bash
bash paratera/05_screen_v03.sh
bash paratera/06_confirm_candidate.sh configs/v03/mosi_anchor.yaml
bash paratera/07_final_five_seeds.sh configs/v03/mosi_anchor.yaml
```

详细说明见 `docs/V03_TSD_TARGET_PLAN_CN.md`。

## 当前已知基线

旧 v0.2 Core-L1 单种子（不含 MBSA/NGRF）为：

- MAE 0.7214
- Corr 0.7937
- Acc-7 46.36%
- Acc-2 85.21%
- F1 85.18%

该数值用于开发定位，不是 v0.3 最终结果。
