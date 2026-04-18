"""手动下载Swin-Base预训练权重"""
import os
from huggingface_hub import hf_hub_download

# 设置代理（如果需要）
# os.environ['HTTP_PROXY'] = 'http://127.0.0.1:7890'
# os.environ['HTTPS_PROXY'] = 'http://127.0.0.1:7890'

print("开始下载Swin-Base预训练权重...")
print("模型: timm/swin_base_patch4_window12_384.ms_in22k_ft_in1k")

try:
    # 下载模型权重
    model_path = hf_hub_download(
        repo_id="timm/swin_base_patch4_window12_384.ms_in22k_ft_in1k",
        filename="pytorch_model.bin",
        cache_dir=None,  # 使用默认缓存目录
    )
    print(f"✅ 下载成功！")
    print(f"   权重路径: {model_path}")
    
    # 也下载config
    config_path = hf_hub_download(
        repo_id="timm/swin_base_patch4_window12_384.ms_in22k_ft_in1k",
        filename="config.json",
        cache_dir=None,
    )
    print(f"   配置路径: {config_path}")
    
except Exception as e:
    print(f"❌ 下载失败: {e}")
    print("\n解决方案:")
    print("1. 检查网络连接")
    print("2. 如果在国内，设置代理:")
    print("   export HTTP_PROXY=http://127.0.0.1:7890")
    print("   export HTTPS_PROXY=http://127.0.0.1:7890")
    print("3. 或者使用镜像站点:")
    print("   export HF_ENDPOINT=https://hf-mirror.com")
    print("4. 或者不使用预训练权重:")
    print("   python train_mef.py model.encoder.pretrained=false")
