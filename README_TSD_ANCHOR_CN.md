# QFSD v0.4：TSD Anchor

本版本新增一个与现有 QFSD 模型隔离的 TSD Anchor，用于先恢复 Common / Pairwise / Private + SACA 的基础能力。

## 安装后检查

```bash
cd /root/shared-nvme/qfsd/code/QFSD_Paratera_MOSI_Aligned
pytest -q
python scripts/smoke_test_tsd_anchor.py
```

## 一次损失量纲审计

```bash
bash paratera/15_tsd_loss_audit.sh \
  configs/tsd_anchor/mosi_paper256_mse.yaml
```

## Validation-only 单种子筛选

```bash
nohup bash paratera/11_screen_tsd_anchor.sh \
  > /root/shared-nvme/qfsd/logs/tsd_anchor_screen_launcher.log \
  2>&1 &
```

查看排名：

```bash
SCREEN=$(cat /root/shared-nvme/qfsd/runs/tsd_anchor_screen.latest)
cat "$SCREEN/ranking.csv"
```

筛选脚本默认删除每个开发候选的 `best.pt`，避免 50GB 共享盘再次写满；保留 `metrics.json`、配置、历史和日志。

## 三随机种子 validation 确认

```bash
bash paratera/12_confirm_tsd_anchor.sh \
  configs/tsd_anchor/<选中配置>.yaml
```

该阶段同样删除开发 checkpoint。

## 冻结后五随机种子 test

```bash
bash paratera/13_final_tsd_anchor.sh \
  configs/tsd_anchor/<最终配置>.yaml
```

最终脚本在共享盘不足 10GiB 时会拒绝启动。

## 边界

这是 clean-room TSD anchor，不是官方 TSD 源码。论文未披露的隐藏维度、loss weights、SACA 头数和 gating 细节均配置化，详见 `docs/TSD_ANCHOR_RECONSTRUCTION_CN.md`。

## 严格复现检查

在真实候选筛选前，先运行两个独立进程的 5-epoch 检查：

```bash
bash paratera/17_repro_check_tsd_anchor.sh \
  configs/tsd_anchor/mosi_paper128_mse.yaml 1111
```

只有出现 `STRICT TSD ANCHOR REPRODUCIBILITY CHECK PASSED`，才进入 validation-only screening。
