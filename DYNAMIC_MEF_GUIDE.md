# 动态 MEF-IST 数据集准备指南

## 核心改变：从同帧对到帧间对

### 原始方案（已弃用）
```
同帧对：frame_i_L + frame_i_H
问题：无运动，可变形对齐模块形同虚设
```

### 新方案（推荐）
```
帧间对：frame_i_L + frame_{i+1}_H
优势：
✓ 帧间有运动，充分测试可变形对齐
✓ 反射率 R 近似一致（物理约束满足）
✓ 充分利用 HDR GT 监督信号
✓ 真正的动态 MEF 问题
```

---

## 数据集统计

### 实际数据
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

---

## 数据准备

### 步骤 1：验证数据源

```bash
cd /home/ljb/program/python/strategyTwo/intrinsic_semantic_transformer
python3 test_real_hdrv_sample.py
```

预期输出：
```
✓ All tests passed!
Total inter-frame pairs (offset=1): 450 scenes × 8.4 pairs/scene = 3768 pairs
```

### 步骤 2：准备数据集

**完整数据集（3,768 对，~50GB）：**
```bash
python3 scripts/prepare_real_hdrv_dataset.py \
  --source /home/ljb/program/paper_study/dataset/one/real_hdrv/Real-HDRV-Training/TIFF_7frames \
  --output ./mef_data \
  --train-ratio 0.8 \
  --motion-offset 1
```

**快速测试（10 scenes，~100 对）：**
```bash
python3 scripts/prepare_real_hdrv_dataset.py \
  --source /home/ljb/program/paper_study/dataset/one/real_hdrv/Real-HDRV-Training/TIFF_7frames \
  --output ./mef_data_test \
  --train-ratio 0.8 \
  --motion-offset 1 \
  --max-scenes 10
```

### 步骤 3：验证输出

```bash
# 检查目录结构
ls -lh mef_data/

# 检查样本数量
wc -l mef_data/train.txt mef_data/val.txt

# 查看样本格式
head -3 mef_data/train.txt
# 输出：
# scene_000_frame_00_frame_01
# scene_000_frame_01_frame_02
# scene_000_frame_02_frame_03

# 查看单个样本
ls -lh mef_data/pairs/scene_000_frame_00_frame_01*
```

---

## 数据格式

### 输入（Real-HDRV）
```
/home/ljb/program/paper_study/dataset/one/real_hdrv/Real-HDRV-Training/TIFF_7frames/
├── scene_000/
│   ├── frame_00/
│   │   ├── 546A4330.tif      (低曝光, 16-bit TIFF)
│   │   ├── 546A4333.tif      (高曝光, 16-bit TIFF)
│   │   └── frame_00.hdr      (HDR GT)
│   ├── frame_01/
│   │   └── ... (同上)
│   └── ... (frame_02 ~ frame_09)
└── scene_001/
    └── ... (同上)
```

### 输出（MEF）
```
./mef_data/
├── pairs/                                    (3,768 对)
│   ├── scene_000_frame_00_frame_01_L.png    (frame_00 低曝光, 16-bit PNG)
│   ├── scene_000_frame_00_frame_01_H.png    (frame_01 高曝光, 16-bit PNG)
│   ├── scene_000_frame_00_frame_01_exposure.json
│   ├── scene_000_frame_01_frame_02_L.png
│   ├── scene_000_frame_01_frame_02_H.png
│   ├── scene_000_frame_01_frame_02_exposure.json
│   └── ... (3,768 × 3 files)
│
├── hdr/                                      (3,768 个 HDR GT)
│   ├── scene_000_frame_00_frame_01_hdr.npy  (frame_00 HDR GT, float32)
│   ├── scene_000_frame_01_frame_02_hdr.npy
│   └── ... (3,768 files)
│
├── train.txt                                 (3,014 行)
│   scene_000_frame_00_frame_01
│   scene_000_frame_01_frame_02
│   ...
│
└── val.txt                                   (754 行)
    scene_001_frame_05_frame_06
    scene_002_frame_03_frame_04
    ...
```

### 曝光元数据格式

```json
{
  "delta_t_L": 0.01,
  "delta_t_H": 0.0259,
  "ratio": 2.59,
  "motion_offset": 1,
  "frame_i": 0,
  "frame_j": 1
}
```

---

## 物理模型

### 观测模型
```
I_L(t_i) = R(t_i) ⊙ S_L(t_i)
I_H(t_j) = R(t_j) ⊙ S_H(t_j)  其中 j = i + motion_offset
```

### 可变形对齐
```
I_H_warped = Warp(I_H(t_j) → t_i)
```

### 分解与重建
```
R_aligned(t_i) = 从 I_L 和 I_H_warped 分解
S_L(t_i), S_H(t_j) = 对应的阴影

重建约束：
  R(t_i) ⊙ S_L(t_i) ≈ I_L(t_i)
  R(t_j) ⊙ S_H(t_j) ≈ I_H(t_j)
```

---

## 存储成本

### 原始数据
```
TIFF (16-bit)：95GB
```

### 转换后数据
```
PNG (16-bit, 无损压缩)：~50GB
NPY (float32, 压缩)：~5GB
总计：~55GB
```

### 总占用
```
原始 + 转换：95GB + 55GB = 150GB
（原始数据保留，用于备份）
```

---

## 训练成本

### 时间估计（V100 GPU）
```
Phase 1 (冻结编码器, 15 epochs):
  - 样本数：3,014
  - 批大小：8
  - 迭代数：377 iter/epoch × 15 = 5,655 iterations
  - 每 iter ~100ms（包括对齐）
  - 总时间：~9 小时

Phase 2 (解冻编码器, 15 epochs):
  - 总时间：~18 小时

总计：~27 小时
```

### 内存占用
```
训练：~10GB (V100)
推理：~4GB
```

---

## 关键改动总结

### 1. 数据准备脚本
- ✓ 改为帧间对（frame_i_L + frame_{i+motion_offset}_H）
- ✓ 保存为 16-bit PNG（精度完整）
- ✓ 添加运动偏移信息到元数据
- ✓ 处理可变帧数的场景

### 2. MEFDataset
- ✓ 加载 16-bit PNG（除以 65535 而不是 255）
- ✓ 加载运动偏移和帧索引信息
- ✓ 返回 motion_offset, frame_i, frame_j

### 3. 物理模型
- ✓ 可变形对齐真正用于处理帧间运动
- ✓ 损失函数充分利用运动约束
- ✓ 置信度图用于运动边界检测

---

## 快速开始

```bash
# 1. 验证数据源
python3 test_real_hdrv_sample.py

# 2. 准备数据（快速测试）
python3 scripts/prepare_real_hdrv_dataset.py \
  --output ./mef_data_test \
  --max-scenes 10

# 3. 验证输出
ls -lh mef_data_test/
wc -l mef_data_test/train.txt mef_data_test/val.txt

# 4. 开始训练
python3 train_mef.py data.dataset.root=./mef_data_test
```

---

## 下一步

1. **立即开始**
   ```bash
   python3 scripts/prepare_real_hdrv_dataset.py --output ./mef_data
   ```

2. **监控训练**
   ```bash
   tensorboard --logdir outputs/
   ```

3. **评估结果**
   - 检查验证集损失
   - 查看可视化输出
   - 计算定量指标（PSNR, SSIM, LPIPS）

---

## 常见问题

**Q: 为什么改为帧间对？**
A: 原始项目目标是解决动态 MEF（有运动）。同帧对无运动，无法测试可变形对齐模块。帧间对引入运动，真正测试动态融合能力。

**Q: 16-bit PNG 会不会太大？**
A: 16-bit PNG 使用无损压缩，大小约为原始 TIFF 的 50%。总占用 ~55GB，可接受。

**Q: 可以使用其他 motion_offset 吗？**
A: 可以。offset=1（连续帧）是推荐值。offset=2,3,... 会增加对齐难度。

**Q: HDR GT 如何使用？**
A: 使用 frame_i 的 HDR 作为参考。在 MEFISTLoss 中作为监督信号。

---

**准备好了吗？开始准备数据吧！** 🚀
