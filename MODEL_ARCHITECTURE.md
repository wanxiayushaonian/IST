# 模型架构文档

## 概述

本项目实现了两个主要的模型架构：
1. **IST (Intrinsic Semantic Transformer)**: 单图像内在图像分解
2. **MEF-IST (Multi-Exposure Fusion IST)**: 多曝光融合内在图像分解

---

## 1. IST Pipeline (单图像模式)

### 1.1 架构图

```
┌─────────────────────────────────────────────────────────────┐
│                    Input Image (B, 3, H, W)                 │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│                   Swin Encoder (Shared)                     │
│  - Backbone: Swin Transformer (timm)                        │
│  - Output: Multi-scale features                             │
│    * f1: (B, 128, H/4, W/4)   [finest]                     │
│    * f2: (B, 256, H/8, W/8)                                 │
│    * f3: (B, 512, H/16, W/16)                               │
│    * f4: (B, 1024, H/32, W/32) [coarsest]                  │
└────────────┬────────────────────────────┬───────────────────┘
             │                            │
             ▼                            ▼
┌────────────────────────┐  ┌────────────────────────────────┐
│  Reflectance Decoder   │  │     Shading Decoder            │
│  - Progressive upsample│  │  - Progressive upsample        │
│  - Skip connections    │  │  - Skip connections            │
│  - Output: R (B,3,H,W) │  │  - Optional: Softplus          │
│  - Range: [0, 1]       │  │  - Output: S (B,3,H,W)         │
└────────────┬───────────┘  └────────────┬───────────────────┘
             │                           │
             └───────────┬───────────────┘
                         │
                         ▼
              ┌──────────────────────┐
              │   Reconstruction     │
              │   R * S = I_recon    │
              │   (B, 3, H, W)       │
              └──────────────────────┘

Optional (Training only):
┌─────────────────────────────────────────────────────────────┐
│              Semantic Decoder (Detachable)                  │
│  - Input: Multi-scale features from Reflectance Decoder    │
│  - Output: Segmentation (B, num_classes, H, W)             │
└─────────────────────────────────────────────────────────────┘
```

### 1.2 关键特性

- **共享编码器**: 单个 Swin Transformer 提取特征
- **双解码器**: 独立的 Reflectance 和 Shading 解码器
- **物理约束**: I = R * S (内在图像分解的基本方程)
- **语义辅助**: 可选的语义分割分支提供额外监督

---

## 2. MEF-IST Pipeline (多曝光模式)

### 2.1 架构图

```
┌──────────────────────────────────────────────────────────────────┐
│  Input: Dual-Exposure Image Pair                                │
│  - image_L (B, 3, H, W) + delta_t_L (exposure time)            │
│  - image_H (B, 3, H, W) + delta_t_H (exposure time)            │
└────────────┬─────────────────────────────┬───────────────────────┘
             │                             │
             ▼                             ▼
┌────────────────────────┐    ┌────────────────────────────────┐
│  Swin Encoder (Shared) │    │  Swin Encoder (Shared)         │
│  Process image_L       │    │  Process image_H               │
└────────────┬───────────┘    └────────────┬───────────────────┘
             │                             │
             │  features_L                 │  features_H
             │  {f1, f2, f3, f4}          │  {f1, f2, f3, f4}
             └──────────────┬──────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│              Cross-Exposure Fusion Module                       │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  Per-Scale Fusion (for each f1, f2, f3, f4):            │  │
│  │                                                           │  │
│  │  1. Deformable Alignment                                 │  │
│  │     - Predict offsets: (B, 2, H, W)                     │  │
│  │     - Predict confidence: (B, 1, H, W)                  │  │
│  │     - Warp features_H to align with features_L          │  │
│  │                                                           │  │
│  │  2. Attention Fusion                                     │  │
│  │     - Concat: [features_L, aligned_H]                   │  │
│  │     - Attention weights: Softmax([w_L, w_H])            │  │
│  │     - Fused = w_L * features_L + w_H * aligned_H        │  │
│  └──────────────────────────────────────────────────────────┘  │
│                                                                 │
│  Output: fused_features {f1, f2, f3, f4}                      │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                  Reflectance Decoder                            │
│  - Input: fused_features                                        │
│  - Output: R (B, 3, H, W) - Shared across exposures           │
│  - Range: [0, 1]                                                │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Shading Decoder                              │
│  - Input: fused_features                                        │
│  - Output: S_raw (B, 3, H, W) - Canonical shading             │
└────────────┬────────────────────────────────┬───────────────────┘
             │                                │
             ▼                                ▼
┌────────────────────────┐      ┌────────────────────────────────┐
│  Exposure Conditioning │      │  Exposure Conditioning         │
│  (FiLM-style)          │      │  (FiLM-style)                  │
│                        │      │                                │
│  log(delta_t_L)        │      │  log(delta_t_H)                │
│       ↓                │      │       ↓                        │
│     MLP                │      │     MLP                        │
│       ↓                │      │       ↓                        │
│  (gamma_L, beta_L)     │      │  (gamma_H, beta_H)             │
│       ↓                │      │       ↓                        │
│  S_L = gamma_L * S_raw │      │  S_H = gamma_H * S_raw         │
│        + beta_L        │      │        + beta_H                │
└────────────┬───────────┘      └────────────┬───────────────────┘
             │                               │
             ▼                               ▼
┌────────────────────────┐      ┌────────────────────────────────┐
│  Reconstruction L      │      │  Reconstruction H              │
│  recon_L = R * S_L     │      │  recon_H = R * S_H             │
│  (B, 3, H, W)          │      │  (B, 3, H, W)                  │
└────────────────────────┘      └────────────────────────────────┘

HDR Reconstruction:
┌─────────────────────────────────────────────────────────────────┐
│  hdr_recon = R * S_raw (canonical, no exposure conditioning)   │
└─────────────────────────────────────────────────────────────────┘
```

### 2.2 关键创新

1. **跨曝光融合**
   - 可变形对齐处理运动和曝光差异
   - 注意力机制自适应融合两个曝光的特征

2. **曝光条件化**
   - FiLM (Feature-wise Linear Modulation) 风格
   - 单个 shading decoder + 两个 conditioning 模块
   - 参数共享,提高效率

3. **物理一致性**
   - 共享 reflectance (物理不变性)
   - 曝光特定的 shading (光照变化)
   - I_L = R * S_L, I_H = R * S_H

---

## 3. 核心模块详解

### 3.1 Swin Encoder

```python
class SwinEncoder(nn.Module):
    """
    基于 timm 的 Swin Transformer 编码器
    
    输入: (B, 3, H, W)
    输出: Dict[str, Tensor]
        - f1: (B, 128, H/4, W/4)
        - f2: (B, 256, H/8, W/8)
        - f3: (B, 512, H/16, W/16)
        - f4: (B, 1024, H/32, W/32)
    """
```

**特点**:
- 预训练权重 (ImageNet-21k)
- 多尺度特征提取
- 层次化注意力机制

### 3.2 Decoder Blocks

#### ConvBlock
```
Conv3x3 (bias=False)
    ↓
GroupNorm (32 groups)
    ↓
GELU
```

#### ResidualBlock
```
Input
  ↓
ConvBlock
  ↓
Conv3x3 + GroupNorm
  ↓
Add (skip connection)
  ↓
GELU
```

#### TransposedConvUpsample
```
ConvTranspose2d (k=4, s=2, p=1)
    ↓
GroupNorm (32 groups)
    ↓
GELU
```

**为什么用 GroupNorm?**
- ✅ 对 batch size 不敏感 (支持 batch_size=1)
- ✅ 训练/推理行为一致
- ✅ 更适合图像重建任务

### 3.3 Deformable Alignment

```
Input: (source_features, reference_features)
    ↓
Concat along channel dim
    ↓
┌─────────────────┐  ┌─────────────────┐
│  Offset Head    │  │ Confidence Head │
│  Conv → Conv    │  │  Conv → Sigmoid │
│  Output: (B,2,H,W)│  │ Output: (B,1,H,W)│
└────────┬────────┘  └─────────────────┘
         │
         ▼
Build sampling grid:
  grid = identity_grid + normalized_offsets
         │
         ▼
F.grid_sample(source, grid, mode='bilinear')
         │
         ▼
aligned_features + confidence
```

**特点**:
- 纯 PyTorch 实现 (无 torchvision.ops 依赖)
- Zero-init offsets (初始为 identity)
- 置信度加权融合

### 3.4 Exposure Conditioning (FiLM)

```
Input: (features, delta_t)
    ↓
log(delta_t)  [数值稳定性]
    ↓
MLP (1 → hidden → hidden)
    ↓
┌──────────────┐  ┌──────────────┐
│  Gamma Head  │  │  Beta Head   │
│  Linear      │  │  Linear      │
└──────┬───────┘  └──────┬───────┘
       │                 │
       ▼                 ▼
   (B, C, 1, 1)     (B, C, 1, 1)
       │                 │
       └────────┬────────┘
                ▼
    gamma * features + beta
```

**初始化策略**:
- gamma_head.bias = 1 (identity modulation)
- beta_head = 0
- 确保训练初期稳定

---

## 4. 训练策略

### 4.1 两阶段训练

**Phase 1: Decoder Training**
```python
model.freeze_encoder()
# 只训练 decoder 参数
optimizer = Adam(model.get_decoder_params(), lr=1e-4)
```

**Phase 2: End-to-End Fine-tuning**
```python
model.unfreeze_encoder()
# 训练所有参数,使用不同学习率
optimizer = Adam([
    {'params': model.get_encoder_params(), 'lr': 1e-5},
    {'params': model.get_decoder_params(), 'lr': 1e-4}
])
```

### 4.2 损失函数组合

**IST Pipeline**:
- Reconstruction Loss (L1/L2)
- Reflectance Smoothness Loss
- Shading Smoothness Loss
- Semantic Segmentation Loss (optional)

**MEF-IST Pipeline**:
- Dual Reconstruction Loss (L_L + L_H)
- HDR Reconstruction Loss
- Reflectance Consistency Loss
- Alignment Confidence Loss
- Exposure Consistency Loss

---

## 5. 配置系统

### 5.1 Hydra 配置结构

```
configs/
├── config.yaml              # 主配置
├── model/
│   ├── ist.yaml            # IST 模型配置
│   └── mef_ist.yaml        # MEF-IST 模型配置
├── data/
│   ├── hypersim.yaml       # 单图像数据集
│   └── mef.yaml            # 多曝光数据集
└── train/
    ├── phase1.yaml         # 阶段1训练
    └── phase2.yaml         # 阶段2训练
```

### 5.2 模型配置示例

```yaml
# configs/model/mef_ist.yaml
encoder:
  backbone: swin_base_patch4_window12_384.ms_in21k
  pretrained: true
  in_channels: [1024, 512, 256, 128]

fusion:
  feature_channels: [1024, 512, 256, 128]

reflectance:
  in_channels: [1024, 512, 256, 128]
  base_channels: 64
  output_channels: 3

shading:
  in_channels: [1024, 512, 256, 128]
  base_channels: 64
  output_channels: 3
  use_softplus: false

exposure_conditioning:
  hidden_dim: 32
  min_exposure: 1.0e-8

semantic:
  in_channels: 128
  num_classes: 40
  enabled: true
```

---

## 6. 代码组织

```
src/model_module/
├── __init__.py
├── ist_pipeline.py              # IST 主模型
├── backbone/
│   ├── __init__.py
│   └── swin_encoder.py          # Swin Transformer 编码器
├── decoders/
│   ├── __init__.py
│   ├── decoder_blocks.py        # 基础解码器模块
│   ├── reflectance_decoder.py   # Reflectance 解码器
│   ├── shading_decoder.py       # Shading 解码器
│   └── semantic_decoder.py      # 语义分割解码器
└── mef/
    ├── __init__.py
    ├── mef_ist_pipeline.py      # MEF-IST 主模型
    ├── deformable_alignment.py  # 可变形对齐
    ├── cross_exposure_fusion.py # 跨曝光融合
    └── exposure_conditioning.py # 曝光条件化
```

---

## 7. 设计原则

### 7.1 模块化
- 每个组件独立实现
- 易于替换和消融实验
- 清晰的接口定义

### 7.2 可配置性
- 所有超参数通过配置文件管理
- 支持命令行覆盖
- 易于实验管理

### 7.3 可扩展性
- 易于添加新的编码器/解码器
- 支持自定义损失函数
- 灵活的训练策略

### 7.4 工程最佳实践
- ✅ 使用 `register_buffer` 自动设备管理
- ✅ GroupNorm 支持小 batch size
- ✅ 完整的类型注解
- ✅ 输入验证和错误处理
- ✅ 清晰的文档和注释

---

## 8. 性能优化

### 8.1 内存优化
- 共享编码器 (IST 和 MEF-IST)
- 梯度检查点 (可选)
- 混合精度训练 (FP16)

### 8.2 计算优化
- 高效的可变形对齐 (grid_sample)
- 分组卷积 (GroupNorm)
- 预训练权重初始化

### 8.3 训练优化
- 两阶段训练策略
- 学习率调度
- 梯度裁剪

---

## 9. 未来改进方向

### 9.1 架构改进
- [ ] 双向对齐 (align L→H 和 H→L)
- [ ] 自适应融合权重 (替代 Softmax)
- [ ] 多尺度 HDR 重建
- [ ] Transformer-based decoder

### 9.2 训练改进
- [ ] 对比学习预训练
- [ ] 自监督学习
- [ ] 知识蒸馏
- [ ] 数据增强策略

### 9.3 应用扩展
- [ ] 视频内在图像分解
- [ ] 实时推理优化
- [ ] 移动端部署
- [ ] 3D 场景理解

---

## 参考文献

1. Swin Transformer: Liu et al., "Swin Transformer: Hierarchical Vision Transformer using Shifted Windows", ICCV 2021
2. FiLM: Perez et al., "FiLM: Visual Reasoning with a General Conditioning Layer", AAAI 2018
3. Deformable Convolution: Dai et al., "Deformable Convolutional Networks", ICCV 2017
4. Intrinsic Images: Barron & Malik, "Shape, Illumination, and Reflectance from Shading", TPAMI 2015

---

**最后更新**: 2026-04-18
**版本**: 1.0
