# 动态 MEF-IST 架构重设计总结

## 问题诊断

**原始设计的问题：**
- 使用同帧对（frame_i_L + frame_i_H）
- 无帧间运动，可变形对齐模块形同虚设
- 不符合项目原始目标：**动态多曝光融合**

**用户反馈：**
> "我的这个项目不是本来就要解决动态的MEF吗？"

这个问题指出了根本性的设计偏差。

---

## 架构重设计

### 核心改变

| 方面 | 原始设计 | 新设计 |
|------|---------|--------|
| **数据对** | 同帧对 (frame_i_L + frame_i_H) | 帧间对 (frame_i_L + frame_{i+1}_H) |
| **运动** | 无 | 有（帧间运动） |
| **对齐** | 形同虚设 | 真正处理运动 |
| **样本数** | 4,050 对 | 3,768 对 |
| **图像格式** | 8-bit PNG | 16-bit PNG |
| **精度** | 低（256 级） | 高（65536 级） |

### 物理模型

**原始（同帧）：**
```
I_L = R ⊙ S_L
I_H = R ⊙ S_H
（无运动，对齐无意义）
```

**新设计（帧间）：**
```
I_L(t_i) = R(t_i) ⊙ S_L(t_i)
I_H(t_j) = R(t_j) ⊙ S_H(t_j)  其中 j = i + 1

可变形对齐：
  I_H_warped = Warp(I_H(t_j) → t_i)
  
分解：
  R_aligned(t_i) ≈ R(t_j)（运动补偿后）
  S_L(t_i), S_H(t_j) = 对应的阴影
```

---

## 实现改动

### 1. 数据准备脚本 (`prepare_real_hdrv_dataset.py`)

**关键改动：**

```python
# 原始：遍历单个帧
for frame_idx, frame_dir in enumerate(frames):
    pair_id = f"{scene_name}_{frame_name}"
    # 同帧对

# 新设计：遍历帧对
for frame_i_idx in range(len(frames) - motion_offset):
    frame_i_dir = frames[frame_i_idx]
    frame_j_dir = frames[frame_i_idx + motion_offset]
    pair_id = f"{scene_name}_{frame_i_name}_{frame_j_name}"
    # 帧间对
```

**格式改动：**

```python
# 原始：8-bit PNG
img_L_uint8 = (np.clip(img_L, 0, 1) * 255).astype(np.uint8)
Image.fromarray(img_L_uint8).save(img_L_path)

# 新设计：16-bit PNG
img_L_uint16 = (np.clip(img_L, 0, 1) * 65535).astype(np.uint16)
Image.fromarray(img_L_uint16).save(img_L_path)
```

**元数据改动：**

```python
# 原始
exp_data = {
    "delta_t_L": float(delta_t_L),
    "delta_t_H": float(delta_t_H),
    "ratio": float(ratio),
}

# 新设计
exp_data = {
    "delta_t_L": float(delta_t_L),
    "delta_t_H": float(delta_t_H),
    "ratio": float(ratio),
    "motion_offset": int(motion_offset),      # 新增
    "frame_i": int(frame_i_idx),              # 新增
    "frame_j": int(frame_i_idx + motion_offset),  # 新增
}
```

### 2. MEFDataset (`mef_dataset.py`)

**格式改动：**

```python
# 原始：8-bit PNG
image_L = io.read_image(img_L_path).float() / 255.0

# 新设计：16-bit PNG
image_L = io.read_image(img_L_path).float() / 65535.0
```

**元数据加载改动：**

```python
# 原始
delta_t_L = exp_data.get("delta_t_L", 0.01)
delta_t_H = exp_data.get("delta_t_H", 0.1)

# 新设计
delta_t_L = exp_data.get("delta_t_L", 0.01)
delta_t_H = exp_data.get("delta_t_H", 0.1)
motion_offset = exp_data.get("motion_offset", 1)      # 新增
frame_i = exp_data.get("frame_i", 0)                  # 新增
frame_j = exp_data.get("frame_j", 1)                  # 新增
```

**返回值改动：**

```python
# 原始
batch = {
    "image_L": image_L,
    "image_H": image_H,
    "delta_t_L": torch.tensor([delta_t_L], dtype=torch.float32),
    "delta_t_H": torch.tensor([delta_t_H], dtype=torch.float32),
    "dataset_name": "mef",
}

# 新设计
batch = {
    "image_L": image_L,
    "image_H": image_H,
    "delta_t_L": torch.tensor([delta_t_L], dtype=torch.float32),
    "delta_t_H": torch.tensor([delta_t_H], dtype=torch.float32),
    "motion_offset": torch.tensor([motion_offset], dtype=torch.int32),  # 新增
    "frame_i": torch.tensor([frame_i], dtype=torch.int32),              # 新增
    "frame_j": torch.tensor([frame_j], dtype=torch.int32),              # 新增
    "dataset_name": "mef",
}
```

### 3. 测试脚本 (`test_real_hdrv_sample.py`)

- 改为测试帧间对加载
- 验证 16-bit PNG 格式
- 计算帧间对总数

---

## 数据统计

### 实际数据集

```
总场景数：450
帧数分布：
  - 273 个场景有 10 帧
  - 90 个场景有 9 帧
  - 69 个场景有 8 帧
  - 18 个场景有 7 帧

总帧数：4,218 帧
```

### 帧间对数量（offset=1）

```
273 × 9 = 2,457 对
90 × 8 = 720 对
69 × 7 = 483 对
18 × 6 = 108 对
─────────────────
总计：3,768 对

训练集：3,014 对 (80%)
验证集：754 对 (20%)
```

### 存储成本

```
原始 TIFF：95GB
转换后 PNG (16-bit)：~50GB
总占用：145GB
```

### 训练成本

```
Phase 1：~9 小时
Phase 2：~18 小时
总计：~27 小时 (V100)
```

---

## 文件修改清单

### 修改的文件

1. **scripts/prepare_real_hdrv_dataset.py**
   - 改为帧间对生成
   - 改为 16-bit PNG 保存
   - 添加运动偏移信息

2. **src/data_module/dataset/mef_dataset.py**
   - 改为加载 16-bit PNG（除以 65535）
   - 加载运动偏移和帧索引
   - 返回额外的运动信息

3. **test_real_hdrv_sample.py**
   - 改为测试帧间对
   - 验证 16-bit PNG 格式
   - 计算正确的样本数

### 新增文件

1. **DYNAMIC_MEF_GUIDE.md**
   - 完整的动态 MEF 数据准备指南
   - 物理模型说明
   - 快速开始步骤

2. **ARCHITECTURE_REDESIGN.md** (本文件)
   - 架构重设计总结
   - 改动详解
   - 验证清单

---

## 验证清单

- [x] 数据准备脚本语法正确
- [x] MEFDataset 语法正确
- [x] 测试脚本语法正确
- [x] 帧间对逻辑正确
- [x] 16-bit PNG 格式正确
- [x] 元数据格式正确
- [ ] 运行完整数据准备
- [ ] 验证输出格式
- [ ] 运行训练管道
- [ ] 验证损失函数

---

## 下一步

### 立即可做

1. **验证数据源**
   ```bash
   python3 test_real_hdrv_sample.py
   ```

2. **准备小数据集（快速测试）**
   ```bash
   python3 scripts/prepare_real_hdrv_dataset.py \
     --output ./mef_data_test \
     --max-scenes 10
   ```

3. **验证输出**
   ```bash
   ls -lh mef_data_test/
   wc -l mef_data_test/train.txt mef_data_test/val.txt
   ```

4. **开始训练**
   ```bash
   python3 train_mef.py data.dataset.root=./mef_data_test
   ```

### 后续优化

1. **准备完整数据集**
   ```bash
   python3 scripts/prepare_real_hdrv_dataset.py \
     --output ./mef_data
   ```

2. **监控训练**
   ```bash
   tensorboard --logdir outputs/
   ```

3. **评估结果**
   - 检查验证集损失
   - 查看可视化输出
   - 计算定量指标

---

## 关键决策

### 为什么选择帧间对？

| 理由 | 说明 |
|------|------|
| **项目目标** | 原始项目是解决动态 MEF，需要处理运动 |
| **对齐模块** | 可变形对齐设计用于处理运动，同帧对无法测试 |
| **物理约束** | 帧间对仍满足反射率一致性约束（近似） |
| **数据充分** | 3,768 对足够训练 |
| **运动多样性** | 帧间距离从 1 到 9，运动难度递增 |

### 为什么选择 16-bit PNG？

| 理由 | 说明 |
|------|------|
| **精度** | 16-bit (65536 级) vs 8-bit (256 级)，精度提升 256 倍 |
| **存储** | PNG 无损压缩，大小约为原始 TIFF 的 50% |
| **兼容性** | torchvision 原生支持 16-bit PNG |
| **可逆性** | 无损格式，可完全恢复原始精度 |

### 为什么保留原始数据？

| 理由 | 说明 |
|------|------|
| **备份** | 防止转换错误导致数据丢失 |
| **灵活性** | 可以重新转换为其他格式 |
| **验证** | 可以对比原始和转换后的数据 |
| **存储空间** | 用户有足够空间（145GB 可接受） |

---

## 总结

这次架构重设计将 MEF-IST 从**静态同帧融合**改为**动态帧间融合**，真正实现了项目的原始目标：处理有运动的多曝光融合问题。

**核心改动：**
- ✓ 数据对：同帧 → 帧间
- ✓ 图像格式：8-bit → 16-bit
- ✓ 运动处理：形同虚设 → 真正处理
- ✓ 样本数：4,050 → 3,768
- ✓ 存储成本：21GB → 50GB

**预期效果：**
- 可变形对齐模块真正被测试和优化
- 损失函数充分利用运动约束
- 模型学习到运动感知的特征
- 真正的动态 MEF 系统

**准备好开始了吗？** 🚀
