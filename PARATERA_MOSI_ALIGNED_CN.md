# 并行智算云：RTX 4090 / PyTorch 2.2.0 / MOSI aligned

这是 QFSD clean-room 重建代码的服务器运行辅助版。它不是丢失服务器源码的逐字节恢复，因此第一次运行用于验证管线与建立可审计基线，不能直接将结果当作论文最终复现值。

## 持久化目录

所有内容放在 `/root/shared-nvme/qfsd`：

- `code/` 代码
- `data/` 数据
- `envs/` Python 虚拟环境
- `cache/` Hugging Face、pip、torch 缓存
- `runs/` checkpoint、日志、预测

## 上传后的目录

将本项目解压成：

`/root/shared-nvme/qfsd/code/QFSD_Paratera_MOSI_Aligned`

将 MOSI aligned 数据放到：

`/root/shared-nvme/qfsd/data/MMSA/MOSI/Processed/aligned_50.pkl`

## 顺序执行

```bash
cd /root/shared-nvme/qfsd/code/QFSD_Paratera_MOSI_Aligned
bash paratera/00_prepare.sh
bash paratera/01_validate_data.sh
bash paratera/02_sanity_train.sh
bash paratera/03_train_seed1111.sh
```

监控：

```bash
tail -f /root/shared-nvme/qfsd/runs/mosi_aligned/latest/console.log
watch -n 2 nvidia-smi
```

结果：

```bash
bash paratera/04_show_result.sh
```

如果 Hugging Face 连接失败，可在运行前设置可用的镜像端点，或把 `bert-base-uncased` 完整目录上传到共享盘，再把配置中的 `model.bert_name` 指向本地目录。
