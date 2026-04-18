#!/usr/bin/env python3
"""Diagnose Real-HDRV dataset structure."""

from pathlib import Path
import sys

source_root = Path("/home/ljb/program/paper_study/dataset/one/real_hdrv/Real-HDRV-Training/TIFF_7frames")

print("=" * 70)
print("Real-HDRV Dataset Diagnosis")
print("=" * 70)

# Check if source exists
if not source_root.exists():
    print(f"✗ Source directory not found: {source_root}")
    sys.exit(1)

print(f"\n✓ Source directory exists: {source_root}")

# Count scenes
scenes = sorted([d for d in source_root.iterdir() if d.is_dir() and d.name.startswith("scene_")])
print(f"\n✓ Found {len(scenes)} scenes")

# Check first few scenes
print(f"\nFirst 5 scenes:")
for scene in scenes[:5]:
    frames = sorted([d for d in scene.iterdir() if d.is_dir() and d.name.startswith("frame_")])
    print(f"  {scene.name}: {len(frames)} frames")

    # Check first frame structure
    if frames:
        frame_0 = frames[0]
        files = list(frame_0.iterdir())
        print(f"    {frame_0.name}:")
        for f in sorted(files):
            print(f"      - {f.name}")

# Check frame count distribution
print(f"\nFrame count distribution:")
frame_counts = {}
for scene in scenes:
    frames = sorted([d for d in scene.iterdir() if d.is_dir() and d.name.startswith("frame_")])
    count = len(frames)
    frame_counts[count] = frame_counts.get(count, 0) + 1

for count in sorted(frame_counts.keys()):
    print(f"  {count} frames: {frame_counts[count]} scenes")

# Calculate inter-frame pairs
print(f"\nInter-frame pairs (offset=1):")
total_pairs = 0
for scene in scenes:
    frames = sorted([d for d in scene.iterdir() if d.is_dir() and d.name.startswith("frame_")])
    if len(frames) > 1:
        pairs = len(frames) - 1
        total_pairs += pairs

print(f"  Total pairs: {total_pairs}")
print(f"  Train (80%): {int(total_pairs * 0.8)}")
print(f"  Val (20%): {int(total_pairs * 0.2)}")

# Check a specific pair
print(f"\nChecking scene_000 frame_00 → frame_01 pair:")
scene_0 = source_root / "scene_000"
if scene_0.exists():
    frame_0 = scene_0 / "frame_00"
    frame_1 = scene_0 / "frame_01"

    if frame_0.exists() and frame_1.exists():
        tiff_L = frame_0 / "546A4330.tif"
        tiff_H = frame_1 / "546A4333.tif"
        hdr = frame_0 / "frame_00.hdr"

        print(f"  frame_00/546A4330.tif: {tiff_L.exists()}")
        print(f"  frame_01/546A4333.tif: {tiff_H.exists()}")
        print(f"  frame_00/frame_00.hdr: {hdr.exists()}")

        if tiff_L.exists():
            print(f"    Size: {tiff_L.stat().st_size / 1024 / 1024:.1f} MB")
        if tiff_H.exists():
            print(f"    Size: {tiff_H.stat().st_size / 1024 / 1024:.1f} MB")

print("\n" + "=" * 70)
print("✓ Diagnosis complete")
print("=" * 70)
