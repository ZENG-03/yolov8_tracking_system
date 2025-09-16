#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLOv8 校园行人/自行车检测系统主程序
提供统一的命令行界面，集成所有功能模块
"""

import argparse
import sys
import os
from pathlib import Path

def main():
    """主程序入口"""
    parser = argparse.ArgumentParser(
        description='YOLOv8 校园行人/自行车检测系统',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 准备数据集
  python main.py prepare-dataset
  
  # 训练模型
  python main.py train --epochs 50
  
  # 图像推理
  python main.py detect --source image.jpg --output result.jpg
  
  # 视频推理
  python main.py detect --source video.mp4 --output result.mp4
  
  # 实时追踪
  python main.py track --camera 0
  
  # 性能监控
  python main.py monitor --duration 30
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='可用命令')
    
    # 数据集准备命令
    prepare_parser = subparsers.add_parser('prepare-dataset', help='准备训练数据集')
    prepare_parser.add_argument('--config', type=str, default='config.yaml', 
                               help='配置文件路径')
    
    # 训练命令
    train_parser = subparsers.add_parser('train', help='训练YOLOv8模型')
    train_parser.add_argument('--config', type=str, default='config.yaml', 
                             help='配置文件路径')
    train_parser.add_argument('--epochs', type=int, default=None, 
                             help='训练轮数')
    train_parser.add_argument('--batch-size', type=int, default=None, 
                             help='批次大小')
    train_parser.add_argument('--imgsz', type=int, default=None, 
                             help='输入图像尺寸')
    train_parser.add_argument('--no-pretrained', action='store_true', 
                             help='不使用预训练权重')
    train_parser.add_argument('--export', type=str, default='onnx', 
                             help='导出格式')
    
    # 检测命令
    detect_parser = subparsers.add_parser('detect', help='目标检测推理')
    detect_parser.add_argument('--config', type=str, default='config.yaml', 
                              help='配置文件路径')
    detect_parser.add_argument('--model', type=str, default=None, 
                              help='模型路径')
    detect_parser.add_argument('--source', type=str, required=True, 
                              help='输入源 (图像/视频路径或目录)')
    detect_parser.add_argument('--output', type=str, default=None, 
                              help='输出路径')
    detect_parser.add_argument('--conf', type=float, default=None, 
                              help='置信度阈值')
    detect_parser.add_argument('--iou', type=float, default=None, 
                              help='NMS IoU阈值')
    detect_parser.add_argument('--batch', action='store_true', 
                              help='批量处理模式')
    detect_parser.add_argument('--no-fps', action='store_true', 
                              help='不显示FPS')
    
    # 追踪命令
    track_parser = subparsers.add_parser('track', help='实时视频追踪')
    track_parser.add_argument('--config', type=str, default='config.yaml', 
                             help='配置文件路径')
    track_parser.add_argument('--model', type=str, default=None, 
                             help='模型路径')
    track_parser.add_argument('--camera', type=int, default=None, 
                             help='摄像头ID')
    track_parser.add_argument('--output', type=str, default=None, 
                             help='输出视频路径')
    
    # 性能监控命令
    monitor_parser = subparsers.add_parser('monitor', help='性能监控')
    monitor_parser.add_argument('--duration', type=int, default=10, 
                               help='监控持续时间(秒)')
    monitor_parser.add_argument('--save', type=str, default=None, 
                               help='保存统计文件路径')
    monitor_parser.add_argument('--plot', type=str, default=None, 
                               help='保存图表路径')
    
    # 系统信息命令
    info_parser = subparsers.add_parser('info', help='显示系统信息')
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    # 执行对应命令
    try:
        if args.command == 'prepare-dataset':
            from prepare_dataset import main as prepare_main
            prepare_main()
            
        elif args.command == 'train':
            from train_model import main as train_main
            # 设置sys.argv以兼容train_model的参数解析
            sys.argv = ['train_model.py']
            if args.epochs:
                sys.argv.extend(['--epochs', str(args.epochs)])
            if args.batch_size:
                sys.argv.extend(['--batch-size', str(args.batch_size)])
            if args.imgsz:
                sys.argv.extend(['--imgsz', str(args.imgsz)])
            if args.no_pretrained:
                sys.argv.append('--no-pretrained')
            if args.export:
                sys.argv.extend(['--export', args.export])
            sys.argv.extend(['--config', args.config])
            train_main()
            
        elif args.command == 'detect':
            from inference import main as detect_main
            # 设置sys.argv以兼容inference的参数解析
            sys.argv = ['inference.py', '--source', args.source]
            if args.model:
                sys.argv.extend(['--model', args.model])
            if args.output:
                sys.argv.extend(['--output', args.output])
            if args.conf:
                sys.argv.extend(['--conf', str(args.conf)])
            if args.iou:
                sys.argv.extend(['--iou', str(args.iou)])
            if args.batch:
                sys.argv.append('--batch')
            if args.no_fps:
                sys.argv.append('--no-fps')
            sys.argv.extend(['--config', args.config])
            detect_main()
            
        elif args.command == 'track':
            from realtime_tracking import main as track_main
            # 设置sys.argv以兼容realtime_tracking的参数解析
            sys.argv = ['realtime_tracking.py']
            if args.model:
                sys.argv.extend(['--model', args.model])
            if args.camera is not None:
                sys.argv.extend(['--camera', str(args.camera)])
            if args.output:
                sys.argv.extend(['--output', args.output])
            sys.argv.extend(['--config', args.config])
            track_main()
            
        elif args.command == 'monitor':
            from performance_monitor import main as monitor_main
            # 设置sys.argv以兼容performance_monitor的参数解析
            sys.argv = ['performance_monitor.py', '--duration', str(args.duration)]
            if args.save:
                sys.argv.extend(['--save', args.save])
            if args.plot:
                sys.argv.extend(['--plot', args.plot])
            monitor_main()
            
        elif args.command == 'info':
            show_system_info()
            
    except ImportError as e:
        print(f"错误: 无法导入模块 - {e}")
        print("请确保已安装所有依赖包: pip install -r requirements.txt")
    except Exception as e:
        print(f"执行命令时出现错误: {e}")

def show_system_info():
    """显示系统信息"""
    print("=== YOLOv8 校园行人/自行车检测系统 ===")
    print()
    
    # Python版本
    print(f"Python版本: {sys.version}")
    
    # 检查依赖包
    print("\n依赖包检查:")
    required_packages = [
        'ultralytics', 'opencv-python', 'numpy', 'torch', 
        'torchvision', 'Pillow', 'matplotlib', 'seaborn', 
        'tqdm', 'PyYAML', 'psutil'
    ]
    
    missing_packages = []
    for package in required_packages:
        try:
            if package == 'opencv-python':
                import cv2
                print(f"  ✓ {package} (OpenCV {cv2.__version__})")
            elif package == 'torch':
                import torch
                print(f"  ✓ {package} (PyTorch {torch.__version__})")
            elif package == 'ultralytics':
                import ultralytics
                print(f"  ✓ {package} (Ultralytics {ultralytics.__version__})")
            elif package == 'Pillow':
                import PIL
                print(f"  ✓ {package} (Pillow {PIL.__version__})")
            elif package == 'PyYAML':
                import yaml
                print(f"  ✓ {package} (PyYAML {yaml.__version__})")
            else:
                __import__(package.replace('-', '_'))
                print(f"  ✓ {package}")
        except ImportError:
            print(f"  ✗ {package} (未安装)")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n缺少依赖包: {', '.join(missing_packages)}")
        print("请运行: pip install -r requirements.txt")
    else:
        print("\n所有依赖包已安装")
    
    # CUDA信息
    try:
        import torch
        if torch.cuda.is_available():
            print(f"\nCUDA可用: 是")
            print(f"CUDA版本: {torch.version.cuda}")
            print(f"GPU数量: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
        else:
            print("\nCUDA可用: 否 (将使用CPU进行推理)")
    except:
        print("\nCUDA信息: 无法获取")
    
    # 项目文件检查
    print("\n项目文件检查:")
    project_files = [
        'config.yaml', 'prepare_dataset.py', 'train_model.py', 
        'inference.py', 'realtime_tracking.py', 'performance_monitor.py'
    ]
    
    for file in project_files:
        if Path(file).exists():
            print(f"  ✓ {file}")
        else:
            print(f"  ✗ {file} (缺失)")
    
    print("\n系统信息显示完成")

if __name__ == "__main__":
    main()
