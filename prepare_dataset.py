#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据集准备脚本
用于准备YOLOv8训练所需的校园行人/自行车检测数据集
"""

import os
import shutil
import yaml
import random
from pathlib import Path
from typing import List, Tuple
import cv2
import numpy as np
from tqdm import tqdm

class DatasetPreparator:
    def __init__(self, config_path: str = "config.yaml"):
        """初始化数据集准备器"""
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        self.dataset_path = Path(self.config['dataset']['path'])
        self.classes = self.config['dataset']['names']
        self.num_classes = self.config['dataset']['nc']
        
        # 创建数据集目录结构
        self._create_directory_structure()
    
    def _create_directory_structure(self):
        """创建数据集目录结构"""
        directories = [
            self.dataset_path / "images" / "train",
            self.dataset_path / "images" / "val", 
            self.dataset_path / "images" / "test",
            self.dataset_path / "labels" / "train",
            self.dataset_path / "labels" / "val",
            self.dataset_path / "labels" / "test"
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
            print(f"创建目录: {directory}")
    
    def convert_annotations(self, source_path: str, output_path: str, 
                          train_ratio: float = 0.7, val_ratio: float = 0.2):
        """
        转换标注文件格式并分割数据集
        
        Args:
            source_path: 原始数据集路径
            output_path: 输出路径
            train_ratio: 训练集比例
            val_ratio: 验证集比例
        """
        source_path = Path(source_path)
        output_path = Path(output_path)
        
        # 收集所有图像文件
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        image_files = []
        
        for ext in image_extensions:
            image_files.extend(source_path.glob(f"**/*{ext}"))
            image_files.extend(source_path.glob(f"**/*{ext.upper()}"))
        
        print(f"找到 {len(image_files)} 个图像文件")
        
        # 随机打乱文件列表
        random.shuffle(image_files)
        
        # 计算分割点
        train_end = int(len(image_files) * train_ratio)
        val_end = train_end + int(len(image_files) * val_ratio)
        
        train_files = image_files[:train_end]
        val_files = image_files[train_end:val_end]
        test_files = image_files[val_end:]
        
        print(f"训练集: {len(train_files)} 文件")
        print(f"验证集: {len(val_files)} 文件")
        print(f"测试集: {len(test_files)} 文件")
        
        # 处理每个分割
        self._process_split(train_files, "train", output_path)
        self._process_split(val_files, "val", output_path)
        self._process_split(test_files, "test", output_path)
    
    def _process_split(self, files: List[Path], split_name: str, output_path: Path):
        """处理数据集分割"""
        images_dir = self.dataset_path / "images" / split_name
        labels_dir = self.dataset_path / "labels" / split_name
        
        for file_path in tqdm(files, desc=f"处理{split_name}集"):
            # 复制图像文件
            dest_image = images_dir / file_path.name
            shutil.copy2(file_path, dest_image)
            
            # 处理对应的标注文件
            label_file = self._find_label_file(file_path)
            if label_file and label_file.exists():
                self._convert_label_format(label_file, labels_dir / f"{file_path.stem}.txt")
    
    def _find_label_file(self, image_path: Path) -> Path:
        """查找对应的标注文件"""
        possible_extensions = ['.txt', '.xml', '.json']
        base_name = image_path.stem
        
        for ext in possible_extensions:
            label_file = image_path.parent / f"{base_name}{ext}"
            if label_file.exists():
                return label_file
        
        return None
    
    def _convert_label_format(self, source_label: Path, dest_label: Path):
        """转换标注格式为YOLO格式"""
        # 这里需要根据具体的标注格式进行转换
        # 假设是COCO格式或其他格式，需要转换为YOLO格式
        # YOLO格式: <class> <x_center> <y_center> <width> <height>
        
        try:
            with open(source_label, 'r', encoding='utf-8') as f:
                content = f.read().strip()
            
            # 这里是一个简化的转换示例
            # 实际使用时需要根据具体的标注格式进行调整
            converted_annotations = self._parse_annotations(content)
            
            with open(dest_label, 'w', encoding='utf-8') as f:
                for annotation in converted_annotations:
                    f.write(f"{annotation}\n")
                    
        except Exception as e:
            print(f"转换标注文件失败 {source_label}: {e}")
    
    def _parse_annotations(self, content: str) -> List[str]:
        """解析标注内容并转换为YOLO格式"""
        # 这是一个示例实现，需要根据实际标注格式调整
        annotations = []
        
        # 假设每行是一个标注，格式为: class_id x_center y_center width height
        lines = content.split('\n')
        for line in lines:
            if line.strip():
                parts = line.strip().split()
                if len(parts) >= 5:
                    class_id = parts[0]
                    x_center = parts[1]
                    y_center = parts[2]
                    width = parts[3]
                    height = parts[4]
                    
                    # 确保类别ID在有效范围内
                    if 0 <= int(class_id) < self.num_classes:
                        annotations.append(f"{class_id} {x_center} {y_center} {width} {height}")
        
        return annotations
    
    def create_sample_dataset(self):
        """创建示例数据集用于测试"""
        print("创建示例数据集...")
        
        # 创建一些示例图像和标注
        sample_images_dir = self.dataset_path / "sample_images"
        sample_images_dir.mkdir(exist_ok=True)
        
        # 生成示例图像
        for i in range(10):
            # 创建随机图像
            img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            img_path = sample_images_dir / f"sample_{i:03d}.jpg"
            cv2.imwrite(str(img_path), img)
            
            # 创建对应的标注文件
            label_path = sample_images_dir / f"sample_{i:03d}.txt"
            with open(label_path, 'w') as f:
                # 随机生成一些标注
                num_objects = random.randint(1, 3)
                for _ in range(num_objects):
                    class_id = random.randint(0, self.num_classes - 1)
                    x_center = random.uniform(0.1, 0.9)
                    y_center = random.uniform(0.1, 0.9)
                    width = random.uniform(0.05, 0.3)
                    height = random.uniform(0.05, 0.3)
                    
                    f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
        
        print(f"创建了示例数据集在: {sample_images_dir}")
        return str(sample_images_dir)

def main():
    """主函数"""
    print("开始准备YOLOv8数据集...")
    
    # 初始化数据集准备器
    preparator = DatasetPreparator()
    
    # 创建示例数据集
    sample_path = preparator.create_sample_dataset()
    
    # 转换数据集
    preparator.convert_annotations(sample_path, preparator.dataset_path)
    
    print("数据集准备完成！")
    print(f"数据集位置: {preparator.dataset_path}")
    print("目录结构:")
    for root, dirs, files in os.walk(preparator.dataset_path):
        level = root.replace(str(preparator.dataset_path), '').count(os.sep)
        indent = ' ' * 2 * level
        print(f"{indent}{os.path.basename(root)}/")
        subindent = ' ' * 2 * (level + 1)
        for file in files[:5]:  # 只显示前5个文件
            print(f"{subindent}{file}")
        if len(files) > 5:
            print(f"{subindent}... 还有 {len(files) - 5} 个文件")

if __name__ == "__main__":
    main()
