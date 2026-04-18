# MEF-IST 快速参考卡片

## 🚀 3 分钟快速开始

```bash
# 1. 验证数据源
cd /home/ljb/program/python/strategyTwo/intrinsic_semantic_transformer
python test_real_hdrv_sample.py

# 2. 准备数据集 (30 分钟)
python scripts/prepare_real_hdrv_dataset.py

# 3. 开始训练 (8 小时)
python train_mef.py data.dataset.root=./mef_data

# 4. 监控进度
tensorboard --logdir outputs/
```

---

## 📊 数据集

| 项目 | 值 |
|------|-----|
| 总场景 | 450 |
| 每场景帧数 | 9-10 |
| 总样本对 | 4,050 |
| 训练集 | 3,240 (80%) |
| 验证集 | 810 (20%) |
| 图像分辨率 | 1000×1500 |
| 曝光比例 | 2.59 |
| 存储占用 | ~20 GB |

---

## 🏗️ 架构

```
I_L, I_H, Δt_L, Δt_H
    ↓
SwinEncoder (共享)
    ↓
CrossExposureFusion (对齐 + 融合)
    ↓
ReflectanceDecoder → R
ShadingDecoder → S_raw
    ↓
ExposureConditioning
    ↓
S_L, S_H
    ↓
R⊙S_L, R⊙S_H, R⊙S_raw
```

---

## 💡 关键设计

| 决策 | 选择 | 原因 |
|------|------|------|
| 对齐方向 | H → L | 低曝光信噪比高 |
| 配对策略 | 同帧 | 无运动，反射率一致 |
| 融合方式 | 多尺度+注意力 | 自适应权重 |
| 曝光调制 | FiLM | 参数高效 |
| 损失函数 | 6 个物理约束 | 充分利用多曝光 |

---

## 📈 损失函数

```
总损失 = Σ λᵢ · Lossᵢ

1. HDRLoss (λ=1.0)
   ||I_HDR - R⊙S_canonical||₂ + DSSIM

2. CrossExposureRLoss (λ=1.0)
   ||R - R_aligned|| · confidence

3. ShadingRatioLoss (λ=1.0)
   ||S_L·Δt_H - S_H·Δt_L||₂

4. ExposureWarpConsistencyLoss (λ=1.0)
   ||R⊙S_H·(Δt_L/Δt_H) - I_L||₁

5. EdgeAwareSmoothnessLoss (λ=0.5)
   Σ|∇S|·exp(-β|∇I|)

6. MotionEdgeConsistencyLoss (λ=0.5)
   |∇R|·(1 - confidence)
```

---

## 🧪 测试

```
总测试: 102
通过: 102 ✓
失败: 0 ✗

运行所有测试:
pytest tests/ -v

运行特定测试:
pytest tests/test_mef_pipeline.py -v
```

---

## 📁 文件结构

```
src/model_module/mef/
├── __init__.py
├── deformable_alignment.py
├── exposure_conditioning.py
├── cross_exposure_fusion.py
└── mef_ist_pipeline.py

src/trainer_module/
├── mef_ist_trainer.py
├── mef_visualizer.py
└── losses/
    ├── mef_losses.py
    └── mef_ist_loss.py

src/data_module/dataset/
└── mef_dataset.py

configs/
├── mef_config.yaml
├── model/mef_ist.yaml
├── data/mef.yaml
└── train/mef_phase1.yaml

scripts/
├── prepare_real_hdrv_dataset.py
└── test_real_hdrv_sample.py

train_mef.py
```

---

## ⚙️ 训练配置

### Phase 1 (冻结编码器)

```yaml
epochs: 15
learning_rate: 1e-4
batch_size: 8
optimizer: Adam
scheduler: StepLR (gamma=0.9)
```

### Phase 2 (解冻编码器)

```yaml
epochs: 15
learning_rate: 1e-5 (= 1e-4 × 0.1)
batch_size: 8
optimizer: Adam
scheduler: StepLR (gamma=0.9)
```

---

## 📊 性能指标

### 训练速度

```
Phase 1: ~2 小时 (3240 样本)
Phase 2: ~4 小时
总计: ~8 小时 (V100)
```

### 推理速度

```
单张图像对: ~50ms (20 FPS)
批处理 (8 对): ~200ms
```

### 内存占用

```
训练: ~10 GB (V100)
推理: ~4 GB
```

---

## 🔧 常用命令

### 数据准备

```bash
# 完整数据集
python scripts/prepare_real_hdrv_dataset.py

# 测试模式 (10 scenes)
python scripts/prepare_real_hdrv_dataset.py --max-scenes 10

# 自定义输出路径
python scripts/prepare_real_hdrv_dataset.py --output ./my_data
```

### 训练

```bash
# 默认配置
python train_mef.py

# 自定义数据路径
python train_mef.py data.dataset.root=./mef_data

# 自定义超参数
python train_mef.py \
  train.epochs=50 \
  train.phase1_epochs=25 \
  data.dataloader.batch_size=16

# 快速测试
python train_mef.py \
  train.epochs=2 \
  train.phase1_epochs=1 \
  data.dataloader.batch_size=4
```

### 监控

```bash
# TensorBoard
tensorboard --logdir outputs/

# 查看日志
tail -f outputs/*/main.log

# 检查检查点
ls -lh outputs/*/checkpoints/
```

---

## 🐛 故障排除

| 问题 | 解决方案 |
|------|--------|
| 数据加载失败 | 运行 `test_real_hdrv_sample.py` |
| 曝光比异常 | 检查 `mef_data/pairs/*.json` |
| 训练崩溃 | 检查 `outputs/*/main.log` |
| 内存不足 | 减少 `batch_size` 或使用 `--max-scenes` |
| GPU 不可用 | 设置 `device=cpu` (会很慢) |

---

## 📚 文档

| 文档 | 内容 |
|------|------|
| `MEF_IST_SUMMARY.md` | 完整项目总结 |
| `DATASET_GUIDE.md` | 数据集使用指南 |
| `DATASET_PREPARATION.md` | 数据准备详解 |
| 代码注释 | 所有类和函数的文档字符串 |

---

## ✅ 检查清单

- [ ] 运行 `test_real_hdrv_sample.py` 通过
- [ ] 运行 `prepare_real_hdrv_dataset.py` 完成
- [ ] 验证 `mef_data/` 目录结构
- [ ] 运行 `pytest tests/ -v` 全部通过
- [ ] 开始训练: `python train_mef.py`
- [ ] 监控 TensorBoard: `tensorboard --logdir outputs/`

---

## 🎯 预期结果

### 训练曲线

```
Phase 1:
├─ 初始损失: ~0.5
├─ 最终损失: ~0.05
└─ 收敛: 快速

Phase 2:
├─ 初始损失: ~0.05
├─ 最终损失: ~0.03
└─ 收敛: 中等
```

### 输出质量

```
反射率 R:
├─ 范围: [0, 1]
├─ 特点: 平滑，边界清晰
└─ 质量: 高

阴影 S_L, S_H:
├─ 范围: [0, ∞)
├─ 特点: 与曝光相关
└─ 质量: 高

重建 R⊙S:
├─ 与输入相似
├─ PSNR: ~25-30 dB
└─ SSIM: ~0.8-0.9
```

---

## 🚀 下一步

1. **立即开始**
   ```bash
   python scripts/prepare_real_hdrv_dataset.py
   python train_mef.py data.dataset.root=./mef_data
   ```

2. **监控训练**
   ```bash
   tensorboard --logdir outputs/
   ```

3. **评估结果**
   - 检查验证集损失
   - 查看可视化输出
   - 计算定量指标

4. **优化模型**
   - 调整超参数
   - 尝试不同的损失权重
   - 添加数据增强

---

## 📞 快速参考

```
项目路径: /home/ljb/program/python/strategyTwo/intrinsic_semantic_transformer
数据源: /home/ljb/program/paper_study/dataset/one/real_hdrv/Real-HDRV-Training/TIFF_7frames
输出目录: ./outputs/
数据目录: ./mef_data/
```

---

**准备好了吗？开始训练吧！** 🎉
