#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLOv8推理脚本
用于图像和视频的目标检测推理
"""

import os
import cv2
import yaml
import argparse
import numpy as np
import time
from pathlib import Path
from typing import List, Tuple, Optional
from ultralytics import YOLO
import torch

class YOLOv8Inference:
    def __init__(self, config_path: str = "config.yaml", model_path: str = None):
        """初始化推理器"""
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        self.classes = self.config['dataset']['names']
        self.inference_config = self.config['inference']
        self.video_config = self.config['video']
        
        # 加载模型
        self.model = self._load_model(model_path)
        
        # 设置颜色映射
        self.colors = self._generate_colors(len(self.classes))
        
        print(f"模型加载完成: {model_path}")
        print(f"类别: {self.classes}")
    
    def _load_model(self, model_path: str = None) -> YOLO:
        """加载YOLOv8模型"""
        if model_path is None:
            # 使用默认模型
            model_path = self.config['model']['type']
        
        try:
            model = YOLO(model_path)
            return model
        except Exception as e:
            print(f"加载模型失败: {e}")
            raise
    
    def _generate_colors(self, num_classes: int) -> List[Tuple[int, int, int]]:
        """生成类别颜色映射"""
        np.random.seed(42)  # 固定随机种子以确保颜色一致
        colors = []
        for i in range(num_classes):
            color = tuple(map(int, np.random.randint(0, 255, 3)))
            colors.append(color)
        return colors
    
    def detect_image(self, image_path: str, output_path: str = None, 
                    conf: float = None, iou: float = None) -> np.ndarray:
        """
        对单张图像进行目标检测
        
        Args:
            image_path: 输入图像路径
            output_path: 输出图像路径
            conf: 置信度阈值
            iou: NMS IoU阈值
            
        Returns:
            标注后的图像
        """
        conf = conf or self.inference_config['conf']
        iou = iou or self.inference_config['iou']
        
        print(f"检测图像: {image_path}")
        
        # 读取图像
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"无法读取图像: {image_path}")
        
        # 执行检测
        results = self.model(image, conf=conf, iou=iou, verbose=False)
        
        # 绘制检测结果
        annotated_image = self._draw_detections(image, results[0])
        
        # 保存结果
        if output_path:
            cv2.imwrite(output_path, annotated_image)
            print(f"结果已保存到: {output_path}")
        
        return annotated_image
    
    def detect_video(self, video_path: str, output_path: str = None,
                    conf: float = None, iou: float = None, 
                    show_fps: bool = True) -> None:
        """
        对视频进行目标检测
        
        Args:
            video_path: 输入视频路径
            output_path: 输出视频路径
            conf: 置信度阈值
            iou: NMS IoU阈值
            show_fps: 是否显示FPS
        """
        conf = conf or self.inference_config['conf']
        iou = iou or self.inference_config['iou']
        
        print(f"检测视频: {video_path}")
        
        # 打开视频
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"无法打开视频: {video_path}")
        
        # 获取视频属性
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"视频信息: {width}x{height}, {fps}fps, {total_frames}帧")
        
        # 设置输出视频
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # 性能统计
        frame_count = 0
        start_time = time.time()
        fps_list = []
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                frame_start_time = time.time()
                
                # 执行检测
                results = self.model(frame, conf=conf, iou=iou, verbose=False)
                
                # 绘制检测结果
                annotated_frame = self._draw_detections(frame, results[0])
                
                # 计算并显示FPS
                if show_fps:
                    frame_time = time.time() - frame_start_time
                    current_fps = 1.0 / frame_time if frame_time > 0 else 0
                    fps_list.append(current_fps)
                    
                    # 在图像上显示FPS
                    cv2.putText(annotated_frame, f"FPS: {current_fps:.1f}", 
                              (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    
                    # 显示进度
                    if frame_count % 30 == 0:  # 每30帧显示一次进度
                        progress = (frame_count / total_frames) * 100
                        avg_fps = np.mean(fps_list[-30:]) if fps_list else 0
                        print(f"进度: {progress:.1f}% ({frame_count}/{total_frames}), "
                              f"平均FPS: {avg_fps:.1f}")
                
                # 保存输出视频
                if output_path:
                    out.write(annotated_frame)
                
                # 显示实时预览
                cv2.imshow('YOLOv8 Detection', annotated_frame)
                
                # 按'q'退出
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        
        finally:
            cap.release()
            if output_path:
                out.release()
            cv2.destroyAllWindows()
            
            # 显示最终统计信息
            total_time = time.time() - start_time
            avg_fps = frame_count / total_time if total_time > 0 else 0
            print(f"\n检测完成!")
            print(f"总帧数: {frame_count}")
            print(f"总时间: {total_time:.2f}秒")
            print(f"平均FPS: {avg_fps:.2f}")
            if output_path:
                print(f"结果已保存到: {output_path}")
    
    def _draw_detections(self, image: np.ndarray, result) -> np.ndarray:
        """在图像上绘制检测结果"""
        annotated_image = image.copy()
        
        if result.boxes is not None:
            boxes = result.boxes
            for box in boxes:
                # 获取边界框坐标
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                
                # 获取类别和置信度
                cls = int(box.cls[0].cpu().numpy())
                conf = float(box.conf[0].cpu().numpy())
                
                # 获取类别名称和颜色
                class_name = self.classes[cls] if cls < len(self.classes) else f"class_{cls}"
                color = self.colors[cls % len(self.colors)]
                
                # 绘制边界框
                cv2.rectangle(annotated_image, (x1, y1), (x2, y2), color, 2)
                
                # 绘制标签背景
                label = f"{class_name} {conf:.2f}"
                (label_width, label_height), _ = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                
                cv2.rectangle(annotated_image, (x1, y1 - label_height - 10), 
                            (x1 + label_width, y1), color, -1)
                
                # 绘制标签文字
                cv2.putText(annotated_image, label, (x1, y1 - 5), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return annotated_image
    
    def batch_detect(self, input_dir: str, output_dir: str = None,
                    conf: float = None, iou: float = None) -> None:
        """
        批量检测图像
        
        Args:
            input_dir: 输入图像目录
            output_dir: 输出图像目录
            conf: 置信度阈值
            iou: NMS IoU阈值
        """
        input_path = Path(input_dir)
        if output_dir:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
        
        # 支持的图像格式
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        image_files = []
        
        for ext in image_extensions:
            image_files.extend(input_path.glob(f"*{ext}"))
            image_files.extend(input_path.glob(f"*{ext.upper()}"))
        
        print(f"找到 {len(image_files)} 个图像文件")
        
        for i, image_file in enumerate(image_files):
            print(f"处理图像 {i+1}/{len(image_files)}: {image_file.name}")
            
            try:
                if output_dir:
                    output_file = output_path / f"detected_{image_file.name}"
                    self.detect_image(str(image_file), str(output_file), conf, iou)
                else:
                    self.detect_image(str(image_file), conf=conf, iou=iou)
            except Exception as e:
                print(f"处理图像 {image_file.name} 时出错: {e}")
                continue
        
        print("批量检测完成!")

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='YOLOv8目标检测推理')
    parser.add_argument('--config', type=str, default='config.yaml', 
                       help='配置文件路径')
    parser.add_argument('--model', type=str, default=None, 
                       help='模型路径')
    parser.add_argument('--source', type=str, required=True, 
                       help='输入源 (图像/视频路径或目录)')
    parser.add_argument('--output', type=str, default=None, 
                       help='输出路径')
    parser.add_argument('--conf', type=float, default=None, 
                       help='置信度阈值')
    parser.add_argument('--iou', type=float, default=None, 
                       help='NMS IoU阈值')
    parser.add_argument('--batch', action='store_true', 
                       help='批量处理模式')
    parser.add_argument('--no-fps', action='store_true', 
                       help='不显示FPS')
    
    args = parser.parse_args()
    
    print("=== YOLOv8 目标检测推理 ===")
    
    # 初始化推理器
    try:
        inference = YOLOv8Inference(args.config, args.model)
    except Exception as e:
        print(f"初始化推理器失败: {e}")
        return
    
    # 检查输入源
    source_path = Path(args.source)
    if not source_path.exists():
        print(f"错误: 输入源不存在: {args.source}")
        return
    
    try:
        if args.batch or source_path.is_dir():
            # 批量处理模式
            inference.batch_detect(args.source, args.output, args.conf, args.iou)
        elif source_path.suffix.lower() in ['.mp4', '.avi', '.mov', '.mkv']:
            # 视频处理
            inference.detect_video(args.source, args.output, args.conf, args.iou, 
                                 not args.no_fps)
        else:
            # 单张图像处理
            inference.detect_image(args.source, args.output, args.conf, args.iou)
    
    except Exception as e:
        print(f"推理过程中出现错误: {e}")
        return

if __name__ == "__main__":
    main()
