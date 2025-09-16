#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLOv8模型训练脚本
用于训练校园行人/自行车检测模型
"""

import os
import yaml
import argparse
from pathlib import Path
from ultralytics import YOLO
import torch

class YOLOv8Trainer:
    def __init__(self, config_path: str = "config.yaml"):
        """初始化训练器"""
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        self.dataset_path = Path(self.config['dataset']['path'])
        self.model_type = self.config['model']['type']
        self.training_config = self.config['training']
        
        # 检查CUDA可用性
        self.device = self._get_device()
        print(f"使用设备: {self.device}")
    
    def _get_device(self):
        """获取训练设备"""
        device_config = self.training_config['device']
        
        if device_config == "auto":
            if torch.cuda.is_available():
                return "cuda"
            else:
                return "cpu"
        else:
            return device_config
    
    def create_dataset_yaml(self):
        """创建数据集配置文件"""
        dataset_yaml = {
            'path': str(self.dataset_path.absolute()),
            'train': self.config['dataset']['train'],
            'val': self.config['dataset']['val'],
            'test': self.config['dataset']['test'],
            'nc': self.config['dataset']['nc'],
            'names': self.config['dataset']['names']
        }
        
        dataset_config_path = self.dataset_path / "dataset.yaml"
        with open(dataset_config_path, 'w', encoding='utf-8') as f:
            yaml.dump(dataset_yaml, f, default_flow_style=False, allow_unicode=True)
        
        print(f"创建数据集配置文件: {dataset_config_path}")
        return dataset_config_path
    
    def train_model(self, epochs: int = None, batch_size: int = None, 
                   imgsz: int = None, pretrained: bool = True):
        """
        训练YOLOv8模型
        
        Args:
            epochs: 训练轮数
            batch_size: 批次大小
            imgsz: 输入图像尺寸
            pretrained: 是否使用预训练权重
        """
        # 使用配置中的参数，如果未提供则使用默认值
        epochs = epochs or self.training_config['epochs']
        batch_size = batch_size or self.training_config['batch_size']
        imgsz = imgsz or self.training_config['imgsz']
        
        print(f"开始训练YOLOv8模型...")
        print(f"模型类型: {self.model_type}")
        print(f"训练轮数: {epochs}")
        print(f"批次大小: {batch_size}")
        print(f"图像尺寸: {imgsz}")
        print(f"使用预训练权重: {pretrained}")
        
        # 创建数据集配置文件
        dataset_config = self.create_dataset_yaml()
        
        # 加载模型
        if pretrained:
            model = YOLO(self.model_type)
        else:
            # 从头开始训练
            model = YOLO('yolov8n.yaml')  # 使用配置文件
        
        # 开始训练
        try:
            results = model.train(
                data=str(dataset_config),
                epochs=epochs,
                batch=batch_size,
                imgsz=imgsz,
                device=self.device,
                project='runs/train',
                name='campus_detection',
                patience=20,  # 早停耐心值
                save=True,
                save_period=10,  # 每10个epoch保存一次
                plots=True,  # 生成训练图表
                verbose=True
            )
            
            print("训练完成！")
            print(f"最佳模型保存在: {results.save_dir}")
            
            # 验证模型
            self.validate_model(model, dataset_config)
            
            return model, results
            
        except Exception as e:
            print(f"训练过程中出现错误: {e}")
            raise
    
    def validate_model(self, model, dataset_config):
        """验证训练好的模型"""
        print("开始验证模型...")
        
        try:
            # 在验证集上评估模型
            metrics = model.val(data=str(dataset_config))
            
            print("验证结果:")
            print(f"mAP50: {metrics.box.map50:.4f}")
            print(f"mAP50-95: {metrics.box.map:.4f}")
            print(f"Precision: {metrics.box.mp:.4f}")
            print(f"Recall: {metrics.box.mr:.4f}")
            
            return metrics
            
        except Exception as e:
            print(f"验证过程中出现错误: {e}")
            return None
    
    def export_model(self, model, format='onnx'):
        """导出模型为不同格式"""
        print(f"导出模型为 {format} 格式...")
        
        try:
            # 导出模型
            exported_model = model.export(format=format)
            print(f"模型已导出到: {exported_model}")
            return exported_model
            
        except Exception as e:
            print(f"导出模型时出现错误: {e}")
            return None

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='YOLOv8模型训练')
    parser.add_argument('--config', type=str, default='config.yaml', 
                       help='配置文件路径')
    parser.add_argument('--epochs', type=int, default=None, 
                       help='训练轮数')
    parser.add_argument('--batch-size', type=int, default=None, 
                       help='批次大小')
    parser.add_argument('--imgsz', type=int, default=None, 
                       help='输入图像尺寸')
    parser.add_argument('--no-pretrained', action='store_true', 
                       help='不使用预训练权重')
    parser.add_argument('--export', type=str, default='onnx', 
                       help='导出格式 (onnx, torchscript, etc.)')
    
    args = parser.parse_args()
    
    print("=== YOLOv8 校园行人/自行车检测模型训练 ===")
    
    # 初始化训练器
    trainer = YOLOv8Trainer(args.config)
    
    # 检查数据集是否存在
    if not trainer.dataset_path.exists():
        print(f"错误: 数据集路径不存在: {trainer.dataset_path}")
        print("请先运行 prepare_dataset.py 准备数据集")
        return
    
    # 开始训练
    try:
        model, results = trainer.train_model(
            epochs=args.epochs,
            batch_size=args.batch_size,
            imgsz=args.imgsz,
            pretrained=not args.no_pretrained
        )
        
        # 导出模型
        if args.export:
            trainer.export_model(model, args.export)
        
        print("\n=== 训练完成 ===")
        print(f"模型保存在: {results.save_dir}")
        print("可以使用 inference.py 进行推理测试")
        
    except Exception as e:
        print(f"训练失败: {e}")
        return

if __name__ == "__main__":
    main()
