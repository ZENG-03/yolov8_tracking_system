#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
实时视频目标追踪脚本
集成摄像头和YOLOv8目标检测，实现实时追踪
"""

import cv2
import yaml
import argparse
import numpy as np
import time
from pathlib import Path
from typing import List, Tuple, Dict, Optional
from ultralytics import YOLO
import torch
from collections import deque

class RealtimeTracker:
    def __init__(self, config_path: str = "config.yaml", model_path: str = None):
        """初始化实时追踪器"""
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        self.classes = self.config['dataset']['names']
        self.inference_config = self.config['inference']
        self.video_config = self.config['video']
        
        # 加载模型
        self.model = self._load_model(model_path)
        
        # 设置颜色映射
        self.colors = self._generate_colors(len(self.classes))
        
        # 追踪相关变量
        self.track_history = {}  # 存储追踪历史
        self.max_history_length = 30  # 最大历史长度
        self.track_counter = 0  # 追踪ID计数器
        
        # 性能统计
        self.fps_history = deque(maxlen=30)  # 存储最近30帧的FPS
        self.detection_history = deque(maxlen=30)  # 存储检测数量历史
        
        print(f"实时追踪器初始化完成")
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
        np.random.seed(42)
        colors = []
        for i in range(num_classes):
            color = tuple(map(int, np.random.randint(0, 255, 3)))
            colors.append(color)
        return colors
    
    def _calculate_iou(self, box1: List[float], box2: List[float]) -> float:
        """计算两个边界框的IoU"""
        x1_1, y1_1, x2_1, y2_1 = box1
        x1_2, y1_2, x2_2, y2_2 = box2
        
        # 计算交集区域
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        if x2_i <= x1_i or y2_i <= y1_i:
            return 0.0
        
        intersection = (x2_i - x1_i) * (y2_i - y1_i)
        
        # 计算并集区域
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def _assign_tracks(self, detections: List[Dict]) -> List[Dict]:
        """为检测结果分配追踪ID"""
        current_tracks = []
        
        for detection in detections:
            best_iou = 0.0
            best_track_id = None
            
            # 寻找最佳匹配的追踪ID
            for track_id, track_info in self.track_history.items():
                if track_info['history']:
                    last_box = track_info['history'][-1]
                    iou = self._calculate_iou(detection['bbox'], last_box)
                    
                    if iou > best_iou and iou > 0.3:  # IoU阈值
                        best_iou = iou
                        best_track_id = track_id
            
            if best_track_id is not None:
                # 更新现有追踪
                detection['track_id'] = best_track_id
                self.track_history[best_track_id]['history'].append(detection['bbox'])
                self.track_history[best_track_id]['last_seen'] = time.time()
                self.track_history[best_track_id]['class'] = detection['class']
                self.track_history[best_track_id]['confidence'] = detection['confidence']
            else:
                # 创建新追踪
                detection['track_id'] = self.track_counter
                self.track_history[self.track_counter] = {
                    'history': [detection['bbox']],
                    'last_seen': time.time(),
                    'class': detection['class'],
                    'confidence': detection['confidence']
                }
                self.track_counter += 1
            
            current_tracks.append(detection)
        
        # 清理过期的追踪
        current_time = time.time()
        expired_tracks = []
        for track_id, track_info in self.track_history.items():
            if current_time - track_info['last_seen'] > 2.0:  # 2秒未检测到则过期
                expired_tracks.append(track_id)
        
        for track_id in expired_tracks:
            del self.track_history[track_id]
        
        return current_tracks
    
    def _draw_tracks(self, frame: np.ndarray, tracks: List[Dict]) -> np.ndarray:
        """在帧上绘制追踪结果"""
        annotated_frame = frame.copy()
        
        for track in tracks:
            x1, y1, x2, y2 = track['bbox']
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            
            track_id = track['track_id']
            class_id = track['class']
            confidence = track['confidence']
            
            # 获取类别名称和颜色
            class_name = self.classes[class_id] if class_id < len(self.classes) else f"class_{class_id}"
            color = self.colors[class_id % len(self.colors)]
            
            # 绘制边界框
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
            
            # 绘制追踪轨迹
            if track_id in self.track_history:
                history = self.track_history[track_id]['history']
                if len(history) > 1:
                    points = []
                    for i, (hx1, hy1, hx2, hy2) in enumerate(history):
                        center_x = int((hx1 + hx2) / 2)
                        center_y = int((hy1 + hy2) / 2)
                        points.append((center_x, center_y))
                    
                    # 绘制轨迹线
                    for i in range(1, len(points)):
                        cv2.line(annotated_frame, points[i-1], points[i], color, 2)
            
            # 绘制标签
            label = f"ID:{track_id} {class_name} {confidence:.2f}"
            (label_width, label_height), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            
            # 标签背景
            cv2.rectangle(annotated_frame, (x1, y1 - label_height - 10), 
                        (x1 + label_width, y1), color, -1)
            
            # 标签文字
            cv2.putText(annotated_frame, label, (x1, y1 - 5), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return annotated_frame
    
    def _draw_stats(self, frame: np.ndarray, fps: float, num_detections: int) -> np.ndarray:
        """在帧上绘制统计信息"""
        # 绘制FPS
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), 
                  cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # 绘制检测数量
        cv2.putText(frame, f"检测: {num_detections}", (10, 70), 
                  cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # 绘制活跃追踪数量
        active_tracks = len(self.track_history)
        cv2.putText(frame, f"追踪: {active_tracks}", (10, 110), 
                  cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # 绘制类别统计
        class_counts = {}
        for track_info in self.track_history.values():
            class_name = self.classes[track_info['class']] if track_info['class'] < len(self.classes) else f"class_{track_info['class']}"
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
        
        y_offset = 150
        for class_name, count in class_counts.items():
            cv2.putText(frame, f"{class_name}: {count}", (10, y_offset), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            y_offset += 30
        
        return frame
    
    def start_tracking(self, camera_id: int = None, output_path: str = None):
        """开始实时追踪"""
        camera_id = camera_id or self.video_config['source']
        
        print(f"启动摄像头 (ID: {camera_id})")
        cap = cv2.VideoCapture(camera_id)
        
        if not cap.isOpened():
            raise ValueError(f"无法打开摄像头 {camera_id}")
        
        # 设置摄像头参数
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.video_config['width'])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.video_config['height'])
        cap.set(cv2.CAP_PROP_FPS, self.video_config['fps'])
        
        # 获取实际摄像头参数
        actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = int(cap.get(cv2.CAP_PROP_FPS))
        
        print(f"摄像头参数: {actual_width}x{actual_height}, {actual_fps}fps")
        
        # 设置输出视频
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, actual_fps, (actual_width, actual_height))
        
        # 性能统计
        frame_count = 0
        start_time = time.time()
        
        print("开始实时追踪...")
        print("按 'q' 退出, 's' 保存截图, 'r' 重置追踪")
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("无法读取摄像头帧")
                    break
                
                frame_count += 1
                frame_start_time = time.time()
                
                # 执行目标检测
                results = self.model(frame, conf=self.inference_config['conf'], 
                                   iou=self.inference_config['iou'], verbose=False)
                
                # 处理检测结果
                detections = []
                if results[0].boxes is not None:
                    boxes = results[0].boxes
                    for box in boxes:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        cls = int(box.cls[0].cpu().numpy())
                        conf = float(box.conf[0].cpu().numpy())
                        
                        detections.append({
                            'bbox': [x1, y1, x2, y2],
                            'class': cls,
                            'confidence': conf
                        })
                
                # 分配追踪ID
                tracks = self._assign_tracks(detections)
                
                # 绘制追踪结果
                annotated_frame = self._draw_tracks(frame, tracks)
                
                # 计算FPS
                frame_time = time.time() - frame_start_time
                current_fps = 1.0 / frame_time if frame_time > 0 else 0
                self.fps_history.append(current_fps)
                avg_fps = np.mean(self.fps_history) if self.fps_history else 0
                
                # 更新检测历史
                self.detection_history.append(len(detections))
                
                # 绘制统计信息
                annotated_frame = self._draw_stats(annotated_frame, avg_fps, len(detections))
                
                # 保存输出视频
                if output_path:
                    out.write(annotated_frame)
                
                # 显示结果
                cv2.imshow('YOLOv8 实时追踪', annotated_frame)
                
                # 键盘事件处理
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("用户退出")
                    break
                elif key == ord('s'):
                    # 保存截图
                    timestamp = time.strftime("%Y%m%d_%H%M%S")
                    screenshot_path = f"screenshot_{timestamp}.jpg"
                    cv2.imwrite(screenshot_path, annotated_frame)
                    print(f"截图已保存: {screenshot_path}")
                elif key == ord('r'):
                    # 重置追踪
                    self.track_history.clear()
                    self.track_counter = 0
                    print("追踪已重置")
        
        finally:
            cap.release()
            if output_path:
                out.release()
            cv2.destroyAllWindows()
            
            # 显示最终统计信息
            total_time = time.time() - start_time
            avg_fps = frame_count / total_time if total_time > 0 else 0
            print(f"\n追踪结束!")
            print(f"总帧数: {frame_count}")
            print(f"总时间: {total_time:.2f}秒")
            print(f"平均FPS: {avg_fps:.2f}")
            if output_path:
                print(f"视频已保存到: {output_path}")

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='YOLOv8实时视频追踪')
    parser.add_argument('--config', type=str, default='config.yaml', 
                       help='配置文件路径')
    parser.add_argument('--model', type=str, default=None, 
                       help='模型路径')
    parser.add_argument('--camera', type=int, default=None, 
                       help='摄像头ID')
    parser.add_argument('--output', type=str, default=None, 
                       help='输出视频路径')
    
    args = parser.parse_args()
    
    print("=== YOLOv8 实时视频追踪系统 ===")
    
    # 初始化追踪器
    try:
        tracker = RealtimeTracker(args.config, args.model)
    except Exception as e:
        print(f"初始化追踪器失败: {e}")
        return
    
    # 开始追踪
    try:
        tracker.start_tracking(args.camera, args.output)
    except Exception as e:
        print(f"追踪过程中出现错误: {e}")
        return

if __name__ == "__main__":
    main()
