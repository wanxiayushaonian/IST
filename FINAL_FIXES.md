# MEF-IST 训练最终修复总结

## 修复的问题

### 1. 输出目录混乱问题 ✅
**问题**: 
- Hydra默认输出到 `outputs/日期/时间`
- 配置文件指定 `outputs/mef_ist/日期/时间`
- 导致两个目录并存，日志分散

**修复**:
- 在 `configs/mef_config.yaml` 中添加 `hydra.run.dir` 配置
- 统一输出到 `outputs/mef_ist/YYYY-MM-DD/HH-MM-SS/`
- 修复 `ist_trainer.py` 和 `mef_ist_trainer.py` 使用 `cfg.get("output_dir", os.getcwd())`

**结果**: 所有训练输出现在统一在 `outputs/mef_ist/` 目录下

### 2. HDR Ground Truth 加载失败 ✅
**问题**: 
- torchvision的 `io.read_image()` 不支持 Radiance HDR (.hdr) 格式
- 所有HDR文件加载失败，训练时缺少ground truth

**修复**:
- 在 `src/data_module/dataset/mef_dataset.py` 中改用 `imageio.v3.imread()`
- 正确处理 (H,W,C) -> (C,H,W) 格式转换
- 添加详细的错误信息

**结果**: HDR ground truth成功加载，shape=(3, 384, 384), 值范围[0.0003, 1.0000]

### 3. 配置文件警告 ✅
**问题**: Hydra警告 "Defaults list is missing `_self_`"

**修复**: 在 `configs/mef_config.yaml` 的 defaults 列表末尾添加 `- _self_`

## 当前训练状态

### 模型信息
- 参数量: 196,283,398 (约196M)
- 架构: MEF-IST with Swin-Base encoder
- 训练阶段:
  - Phase 1: 编码器冻结 (默认15 epochs)
  - Phase 2: 端到端微调 (默认15 epochs)

### 数据集信息
- 训练集: 3,050 样本对
- 验证集: 718 样本对
- 数据格式: 16-bit PNG + HDR ground truth
- 图像尺寸: 384x384

### 训练进度
```
Epoch 0 [0/1525] Loss: 0.6547
Epoch 0 [50/1525] Loss: 0.0345
```
Loss从0.65快速下降到0.03，模型正在学习 ✅

### 输出目录结构
```
outputs/mef_ist/
└── 2026-04-18/
    └── 11-24-57/
        ├── .hydra/              # Hydra配置
        ├── train_mef.log        # 训练日志
        ├── tb/                  # TensorBoard日志
        ├── checkpoints/         # 模型检查点
        └── visualizations/      # 可视化结果
```

## 训练命令

### 完整训练 (30 epochs)
```bash
python train_mef.py
```

### 测试训练 (不使用预训练权重)
```bash
python train_mef.py model.encoder.pretrained=false
```

### 自定义参数
```bash
python train_mef.py \
  train.epochs=30 \
  train.phase1_epochs=15 \
  data.dataloader.batch_size=4 \
  data.dataloader.num_workers=4
```

### 查看TensorBoard
```bash
tensorboard --logdir outputs/mef_ist/2026-04-18/11-24-57/tb
```

## 已修复的文件

1. `configs/mef_config.yaml` - 添加Hydra输出目录配置和_self_
2. `src/data_module/dataset/mef_dataset.py` - 使用imageio加载HDR文件
3. `src/trainer_module/ist_trainer.py` - 使用cfg.get()获取output_dir
4. `src/trainer_module/mef_ist_trainer.py` - 使用cfg.get()获取output_dir

## 清理旧文件

旧的 `outputs/2026-04-18/` 目录是之前配置产生的，可以安全删除：
```bash
rm -rf outputs/2026-04-18/
```

## 下一步

1. **下载预训练权重**: 确保网络稳定，下载Swin-Base预训练权重
2. **开始完整训练**: 
   ```bash
   python train_mef.py train.epochs=30
   ```
3. **监控训练**: 
   - 查看日志: `tail -f outputs/mef_ist/YYYY-MM-DD/HH-MM-SS/train_mef.log`
   - TensorBoard: `tensorboard --logdir outputs/mef_ist/`
4. **评估结果**: 训练完成后在验证集上评估

## 验证清单

- [x] 模型初始化成功 (196M参数)
- [x] 数据集加载成功 (3050训练 + 718验证)
- [x] HDR ground truth加载成功
- [x] 训练循环正常运行
- [x] Loss正常下降 (0.65 -> 0.03)
- [x] 输出目录统一到 outputs/mef_ist/
- [x] TensorBoard日志正常记录
- [x] 可视化结果正常保存
