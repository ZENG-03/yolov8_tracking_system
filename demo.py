#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLOv8 校园行人/自行车检测系统演示脚本
展示系统的完整功能
"""

import os
import sys
import time
import subprocess
from pathlib import Path

def print_banner():
    """打印系统横幅"""
    print("=" * 60)
    print("🚀 YOLOv8 校园行人/自行车检测系统演示")
    print("=" * 60)
    print()

def check_system():
    """检查系统状态"""
    print("📋 步骤 1: 检查系统状态")
    print("-" * 40)
    
    try:
        result = subprocess.run([sys.executable, "main.py", "info"], 
                              capture_output=True, text=True, timeout=30)
        if result.returncode == 0:
            print("✅ 系统检查通过")
            return True
        else:
            print("❌ 系统检查失败")
            print(result.stderr)
            return False
    except Exception as e:
        print(f"❌ 系统检查出错: {e}")
        return False

def prepare_dataset():
    """准备数据集"""
    print("\n📊 步骤 2: 准备示例数据集")
    print("-" * 40)
    
    try:
        result = subprocess.run([sys.executable, "main.py", "prepare-dataset"], 
                              capture_output=True, text=True, timeout=60)
        if result.returncode == 0:
            print("✅ 数据集准备完成")
            return True
        else:
            print("❌ 数据集准备失败")
            print(result.stderr)
            return False
    except Exception as e:
        print(f"❌ 数据集准备出错: {e}")
        return False

def test_performance_monitor():
    """测试性能监控"""
    print("\n📈 步骤 3: 测试性能监控")
    print("-" * 40)
    
    try:
        result = subprocess.run([sys.executable, "main.py", "monitor", "--duration", "3"], 
                              capture_output=True, text=True, timeout=30)
        if result.returncode == 0:
            print("✅ 性能监控测试通过")
            # 提取关键信息
            output = result.stdout
            if "性能评分:" in output:
                score_line = [line for line in output.split('\n') if "性能评分:" in line][0]
                print(f"📊 {score_line}")
            return True
        else:
            print("❌ 性能监控测试失败")
            print(result.stderr)
            return False
    except Exception as e:
        print(f"❌ 性能监控测试出错: {e}")
        return False

def test_image_detection():
    """测试图像检测"""
    print("\n🖼️  步骤 4: 测试图像检测")
    print("-" * 40)
    
    # 检查是否有示例图像
    sample_images = list(Path("dataset/images/train").glob("*.jpg"))
    if not sample_images:
        print("⚠️  没有找到示例图像，跳过图像检测测试")
        return True
    
    test_image = sample_images[0]
    output_image = "demo_detection_result.jpg"
    
    try:
        result = subprocess.run([
            sys.executable, "main.py", "detect", 
            "--source", str(test_image),
            "--output", output_image
        ], capture_output=True, text=True, timeout=60)
        
        if result.returncode == 0:
            print("✅ 图像检测测试通过")
            if Path(output_image).exists():
                print(f"📸 检测结果已保存: {output_image}")
            return True
        else:
            print("❌ 图像检测测试失败")
            print(result.stderr)
            return False
    except Exception as e:
        print(f"❌ 图像检测测试出错: {e}")
        return False

def show_usage_examples():
    """显示使用示例"""
    print("\n📖 步骤 5: 使用示例")
    print("-" * 40)
    
    examples = [
        ("系统信息检查", "python main.py info"),
        ("准备数据集", "python main.py prepare-dataset"),
        ("训练模型", "python main.py train --epochs 10"),
        ("图像检测", "python main.py detect --source image.jpg --output result.jpg"),
        ("视频检测", "python main.py detect --source video.mp4 --output result.mp4"),
        ("实时追踪", "python main.py track --camera 0"),
        ("性能监控", "python main.py monitor --duration 30"),
        ("批量检测", "python main.py detect --source images_folder/ --batch"),
    ]
    
    for i, (desc, cmd) in enumerate(examples, 1):
        print(f"{i}. {desc}")
        print(f"   命令: {cmd}")
        print()

def show_system_features():
    """显示系统特性"""
    print("\n🎯 系统特性")
    print("-" * 40)
    
    features = [
        "✅ 基于YOLOv8的高精度目标检测",
        "✅ 实时视频流处理和追踪",
        "✅ 多目标追踪和ID分配",
        "✅ 性能监控和FPS显示",
        "✅ 批量图像和视频处理",
        "✅ 自定义数据集训练支持",
        "✅ 多种模型格式导出",
        "✅ 完整的命令行界面",
        "✅ 详细的配置管理",
        "✅ 跨平台支持 (Windows/Linux/macOS)",
    ]
    
    for feature in features:
        print(f"  {feature}")

def show_deployment_info():
    """显示部署信息"""
    print("\n🚀 部署信息")
    print("-" * 40)
    
    print("📦 快速部署:")
    print("  1. 克隆项目: git clone <repository-url>")
    print("  2. 进入目录: cd yolov8_tracking_system")
    print("  3. 安装依赖: pip install -r requirements.txt")
    print("  4. 检查系统: python main.py info")
    print("  5. 开始使用: python main.py --help")
    print()
    
    print("🔧 自动化部署:")
    print("  python deploy.py")
    print()
    
    print("📁 项目结构:")
    project_structure = """
yolov8_tracking_system/
├── config.yaml              # 配置文件
├── requirements.txt          # 依赖包列表
├── main.py                  # 主程序入口
├── deploy.py                # 部署脚本
├── prepare_dataset.py       # 数据集准备
├── train_model.py           # 模型训练
├── inference.py             # 推理脚本
├── realtime_tracking.py     # 实时追踪
├── performance_monitor.py   # 性能监控
├── README.md                # 说明文档
└── dataset/                 # 数据集目录
    ├── images/
    │   ├── train/
    │   ├── val/
    │   └── test/
    └── labels/
        ├── train/
        ├── val/
        └── test/
"""
    print(project_structure)

def main():
    """主演示函数"""
    print_banner()
    
    # 检查系统状态
    if not check_system():
        print("❌ 系统检查失败，请先解决系统问题")
        return
    
    # 准备数据集
    if not prepare_dataset():
        print("❌ 数据集准备失败")
        return
    
    # 测试性能监控
    if not test_performance_monitor():
        print("❌ 性能监控测试失败")
        return
    
    # 测试图像检测
    if not test_image_detection():
        print("❌ 图像检测测试失败")
        return
    
    # 显示使用示例
    show_usage_examples()
    
    # 显示系统特性
    show_system_features()
    
    # 显示部署信息
    show_deployment_info()
    
    print("\n" + "=" * 60)
    print("🎉 演示完成！系统已准备就绪。")
    print("=" * 60)
    print()
    print("💡 下一步:")
    print("  1. 运行 'python main.py track' 开始实时追踪")
    print("  2. 运行 'python main.py train' 训练自定义模型")
    print("  3. 查看 README.md 了解更多详细信息")
    print()
    print("📞 如有问题，请查看文档或提交Issue")

if __name__ == "__main__":
    main()
