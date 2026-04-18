# MEF-IST Training Configuration Fixes

## Summary

Successfully resolved all configuration and code issues to enable MEF-IST model training. Training is now working with loss decreasing from 0.5558 to 0.0156 in the first 50 batches.

## Issues Fixed

### 1. Swin Transformer Output Format Issue
**Problem**: Swin Transformer outputs features in (B, H, W, C) format, but the rest of the pipeline expects (B, C, H, W).

**Fix**: Added permute operation in `src/model_module/backbone/swin_encoder.py`:
```python
features = self.backbone(x)  # (B, H, W, C) format
# Convert from (B, H, W, C) to (B, C, H, W)
features = [f.permute(0, 3, 1, 2).contiguous() for f in features]
```

### 2. Channel Order Convention Mismatch
**Problem**: Different modules expect channels in different orders:
- Decoders expect: [f4, f3, f2, f1] = [1024, 512, 256, 128] (deepest to shallowest)
- CrossExposureFusion expects: [f1, f2, f3, f4] = [128, 256, 512, 1024] (shallowest to deepest)

**Fix**: Updated `configs/model/mef_ist.yaml` to use correct conventions for each module:
```yaml
encoder:
  in_channels: [1024, 512, 256, 128]  # Decoder order: f4, f3, f2, f1

fusion:
  feature_channels: [128, 256, 512, 1024]  # Fusion order: f1, f2, f3, f4

reflectance:
  in_channels: [1024, 512, 256, 128]  # Decoder order: f4, f3, f2, f1

shading:
  in_channels: [1024, 512, 256, 128]  # Decoder order: f4, f3, f2, f1
```

### 3. Semantic Decoder Channel Configuration
**Problem**: Semantic decoder was configured with 64 channels but should be 128 to match the multi-scale feature projections from reflectance decoder.

**Fix**: Updated `configs/model/mef_ist.yaml`:
```yaml
semantic:
  in_channels: 128  # Changed from 64
  num_classes: 40
  enabled: true
```

### 4. 16-bit PNG Loading Issue
**Problem**: torchvision's `read_image` doesn't support 16-bit PNG images.

**Fix**: Switched to PIL for loading 16-bit PNGs in `src/data_module/dataset/mef_dataset.py`:
```python
from PIL import Image
image_L = torch.from_numpy(np.array(Image.open(img_L_path))).permute(2, 0, 1).float() / 65535.0
image_H = torch.from_numpy(np.array(Image.open(img_H_path))).permute(2, 0, 1).float() / 65535.0
```

### 5. Training Config Structure
**Problem**: Training config had nested `train.train` structure instead of flat `train` structure.

**Fix**: Flattened `configs/train/mef_phase1.yaml` to remove extra nesting level.

### 6. Dataset Root Path Interpolation
**Problem**: Hydra config used unsupported `${data_root:mef_data/}` interpolation syntax.

**Fix**: Changed to direct path in `configs/data/mef.yaml`:
```yaml
dataset:
  root: mef_data/  # Changed from ${data_root:mef_data/}
```

### 7. Invalid Pretrained Model Tag
**Problem**: Old timm model naming convention `swin_base_patch4_window12_384.ms_in21k` no longer valid.

**Fix**: Updated to `swin_base_patch4_window12_384` in configs.

### 8. Out Indices Configuration
**Problem**: out_indices was [1, 2, 3, 4] but should be [0, 1, 2, 3] for Python 0-based indexing.

**Fix**: Updated `configs/model/mef_ist.yaml` and added list-to-tuple conversion in encoder.

## Training Command

To start training with pretrained weights (requires stable network):
```bash
python train_mef.py
```

To start training without pretrained weights (for testing):
```bash
python train_mef.py model.encoder.pretrained=false
```

To customize training parameters:
```bash
python train_mef.py \
  train.epochs=30 \
  train.phase1_epochs=15 \
  data.dataloader.batch_size=4 \
  data.dataloader.num_workers=4
```

## Dataset Status

- Training samples: 3,050 pairs
- Validation samples: 718 pairs
- Location: `mef_data/`
- Format: 16-bit PNG pairs with exposure metadata

## Model Status

- Total parameters: 194,880,390
- Architecture: MEF-IST with Swin-Base encoder
- Training: Successfully running with decreasing loss
- Phase 1: Encoder frozen (15 epochs default)
- Phase 2: End-to-end fine-tuning (15 epochs default)

## Next Steps

1. **Download pretrained weights**: Ensure stable network connection to download Swin-Base pretrained weights from HuggingFace
2. **Start full training**: Run with default 30 epochs (15 phase1 + 15 phase2)
3. **Monitor training**: Check TensorBoard logs in `outputs/mef_ist/`
4. **Evaluate results**: Validate on test set after training completes

## Files Modified

1. `src/model_module/backbone/swin_encoder.py` - Added permute for format conversion
2. `src/data_module/dataset/mef_dataset.py` - Switched to PIL for 16-bit PNG loading
3. `configs/model/mef_ist.yaml` - Fixed channel configurations and semantic decoder
4. `configs/train/mef_phase1.yaml` - Flattened config structure
5. `configs/data/mef.yaml` - Fixed dataset root path
