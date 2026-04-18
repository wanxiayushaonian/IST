import cv2
import numpy as np
import matplotlib.pyplot as plt

def rgb_to_yuv(rgb):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    u = (b - y) * 0.492
    v = (r - y) * 0.877
    return np.stack([y, u, v], axis=-1)

def yuv_to_rgb(yuv):
    y, u, v = yuv[..., 0], yuv[..., 1], yuv[..., 2]
    r = y + v / 0.877
    g = y - 0.299 * v / 0.877 - 0.114 * u / 0.492
    b = y + u / 0.492
    return np.clip(np.stack([r, g, b], axis=-1), 0, 1)

def intrinsic_decomposition_from_yuv(rgb, yuv, bilateral_d=9, bilateral_sc=75, bilateral_ss=75):
    y = yuv[..., 0]
    s = cv2.bilateralFilter(y.astype(np.float32), d=bilateral_d, sigmaColor=bilateral_sc, sigmaSpace=bilateral_ss)
    s = np.clip(s, 0.01, 1)
    r_y = y / s
    r_y = np.clip(r_y, 0, 1)
    r_yuv = np.stack([r_y, yuv[..., 1], yuv[..., 2]], axis=-1)
    r = yuv_to_rgb(r_yuv)
    return r, s

def display_results(original, yuv, r_yuv, s):
    y, u, v = yuv[..., 0], yuv[..., 1], yuv[..., 2]
    u_disp = (u + 0.436) / (2 * 0.436)
    v_disp = (v + 0.615) / (2 * 0.615)

    # 方法2：直接用 RGB 除以 S 得到反射率
    r_direct = original / (s[..., np.newaxis] + 1e-6)
    r_direct = np.clip(r_direct, 0, 1)

    # 重建图像 (基于 r_yuv 和 s)
    reconstructed = r_yuv * s[..., np.newaxis]
    mse = np.mean((original - reconstructed) ** 2)

    # 计算两种反射率的差异
    diff_ref = np.abs(r_yuv - r_direct)
    # 为了显示差异，取各通道最大值作为灰度图
    diff_ref_gray = np.max(diff_ref, axis=-1)

    fig, axes = plt.subplots(3, 3, figsize=(12, 12))

    # 第一行：原始图像和 YUV 分量
    axes[0,0].imshow(original)
    axes[0,0].set_title('Original RGB')
    axes[0,0].axis('off')
    axes[0,1].imshow(y, cmap='gray')
    axes[0,1].set_title('Y (Luminance)')
    axes[0,1].axis('off')
    axes[0,2].imshow(u_disp, cmap='gray')
    axes[0,2].set_title('U (Chroma)')
    axes[0,2].axis('off')

    # 第二行：V 分量、两种反射率
    axes[1,0].imshow(v_disp, cmap='gray')
    axes[1,0].set_title('V (Chroma)')
    axes[1,0].axis('off')
    axes[1,1].imshow(r_yuv)
    axes[1,1].set_title('Reflectance R (from YUV)')
    axes[1,1].axis('off')
    axes[1,2].imshow(r_direct)
    axes[1,2].set_title('Reflectance R (I / S direct)')
    axes[1,2].axis('off')

    # 第三行：光照 S、重建图像、两种反射率的差异
    axes[2,0].imshow(s, cmap='gray')
    axes[2,0].set_title('Shading S')
    axes[2,0].axis('off')
    axes[2,1].imshow(reconstructed)
    axes[2,1].set_title(f'Reconstructed (R×S)\nMSE={mse:.5f}')
    axes[2,1].axis('off')
    axes[2,2].imshow(diff_ref_gray, cmap='hot')
    axes[2,2].set_title('Diff: R_YUV vs R_direct')
    axes[2,2].axis('off')

    plt.tight_layout()
    plt.show()

def create_synthetic_image():
    size = 256
    r_channel = np.ones((size, size))
    g_channel = np.ones((size, size))
    b_channel = np.ones((size, size))
    block = size // 4
    r_channel[block:2*block, block:2*block] = 0.8
    g_channel[block:2*block, block:2*block] = 0.2
    b_channel[block:2*block, block:2*block] = 0.2
    r_channel[2*block:3*block, 2*block:3*block] = 0.2
    g_channel[2*block:3*block, 2*block:3*block] = 0.8
    b_channel[2*block:3*block, 2*block:3*block] = 0.2
    x = np.linspace(-1, 1, size)
    y = np.linspace(-1, 1, size)
    xx, yy = np.meshgrid(x, y)
    shading = 0.3 + 0.7 * (1 - (xx**2 + yy**2)**0.5)
    shading = np.clip(shading, 0.2, 1.0)
    r = np.stack([r_channel, g_channel, b_channel], axis=-1)
    s = shading[..., np.newaxis]
    image = r * s
    return np.clip(image, 0, 1)

def main(image_path=None):
    if image_path:
        img_bgr = cv2.imread(image_path)
        if img_bgr is None:
            print(f"无法读取图像：{image_path}，使用合成图像")
            image = create_synthetic_image()
        else:
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            image = img_rgb.astype(np.float32) / 255.0
    else:
        image = create_synthetic_image()

    yuv = rgb_to_yuv(image)
    r_yuv, s = intrinsic_decomposition_from_yuv(image, yuv)
    display_results(image, yuv, r_yuv, s)

    print("演示说明：")
    print("1. YUV 分解得到亮度 Y 和色度 U/V。")
    print("2. 基于 YUV 的内在分解：从 Y 估计光照 S（双边滤波），保持 U/V 不变得到反射率 R_YUV。")
    print("3. 同时展示直接使用 I / S 得到的反射率 R_direct。两者差异很小（尤其在色度均匀区域）。")
    print("4. R_YUV 由于保留了原始色度信息，颜色更准确；R_direct 可能会在暗部放大噪声。")

if __name__ == '__main__':
    main('/home/ljb/program/paper_study/dataset/one/real_hdrv/Real-HDRV-Training/TIFF_7frames/scene_458/frame_00/546A6869.tif')  # 可改为 main('your_image.jpg')