# 输出目录结构修复完成

## 问题
之前的输出分散在多个位置：
- `outputs/2026-04-18/` - Hydra默认输出
- `outputs/mef_ist/` - 配置指定的输出
- `tb/` - TensorBoard日志在项目根目录
- `visualizations/` - 可视化结果在项目根目录

## 解决方案
使用Hydra的`HydraConfig.get().runtime.output_dir`获取正确的输出目录，而不是`os.getcwd()`。

## 修复后的目录结构

```
outputs/mef_ist/
└── YYYY-MM-DD/
    └── HH-MM-SS/
        ├── .hydra/              # Hydra配置快照
        │   ├── config.yaml
        │   ├── hydra.yaml
        │   └── overrides.yaml
        ├── train_mef.log        # 训练日志
        ├── checkpoints/         # 模型检查点
        │   ├── best_model.pt
        │   ├── checkpoint_epoch_10.pt
        │   └── checkpoint_latest.pt
        ├── tb/                  # TensorBoard日志
        │   └── events.out.tfevents.*
        └── visualizations/      # 可视化结果
            ├── train_epoch_0000.png
            ├── train_epoch_0005.png
            └── val_epoch_0005.png
```

## 优势

1. **集中管理**: 所有输出在同一个时间戳目录下
2. **易于查找**: 不需要在多个目录间切换
3. **易于清理**: 删除整个时间戳目录即可
4. **易于备份**: 复制整个时间戳目录即可保存完整实验
5. **易于比较**: 不同实验的输出完全隔离

## 使用方法

### 查看训练日志
```bash
tail -f outputs/mef_ist/2026-04-18/14-18-17/train_mef.log
```

### 启动TensorBoard
```bash
tensorboard --logdir outputs/mef_ist/2026-04-18/14-18-17/tb
# 或查看所有实验
tensorboard --logdir outputs/mef_ist/
```

### 查看可视化结果
```bash
ls outputs/mef_ist/2026-04-18/14-18-17/visualizations/
```

### 加载检查点
```python
import torch
checkpoint = torch.load('outputs/mef_ist/2026-04-18/14-18-17/checkpoints/best_model.pt')
```

## 修改的文件

1. `src/trainer_module/ist_trainer.py` - 使用HydraConfig获取输出目录
2. `src/trainer_module/mef_ist_trainer.py` - 使用HydraConfig获取输出目录
3. `configs/mef_config.yaml` - 配置Hydra输出目录

## 验证

✅ 所有输出在 `outputs/mef_ist/YYYY-MM-DD/HH-MM-SS/`
✅ 项目根目录干净，无残留文件
✅ TensorBoard日志在正确位置
✅ 可视化结果在正确位置
✅ 检查点在正确位置
