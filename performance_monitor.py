#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
性能监控脚本
用于监测YOLOv8目标检测系统的性能指标
"""

import time
import psutil
import threading
import numpy as np
import matplotlib.pyplot as plt
from collections import deque
import json
from pathlib import Path
from typing import Dict, List, Optional
import cv2
import torch

class PerformanceMonitor:
    def __init__(self, max_history: int = 1000):
        """初始化性能监控器"""
        self.max_history = max_history
        
        # 性能指标历史记录
        self.fps_history = deque(maxlen=max_history)
        self.cpu_usage_history = deque(maxlen=max_history)
        self.memory_usage_history = deque(maxlen=max_history)
        self.gpu_usage_history = deque(maxlen=max_history)
        self.gpu_memory_history = deque(maxlen=max_history)
        self.inference_time_history = deque(maxlen=max_history)
        self.detection_count_history = deque(maxlen=max_history)
        
        # 统计信息
        self.start_time = time.time()
        self.frame_count = 0
        self.total_detections = 0
        
        # 监控线程
        self.monitoring = False
        self.monitor_thread = None
        
        # 检查GPU可用性
        self.gpu_available = torch.cuda.is_available()
        if self.gpu_available:
            self.gpu_device = torch.cuda.current_device()
            print(f"GPU监控已启用: {torch.cuda.get_device_name(self.gpu_device)}")
        else:
            print("GPU监控未启用 (CUDA不可用)")
    
    def start_monitoring(self):
        """开始性能监控"""
        if self.monitoring:
            return
        
        self.monitoring = True
        self.monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.monitor_thread.start()
        print("性能监控已启动")
    
    def stop_monitoring(self):
        """停止性能监控"""
        self.monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join()
        print("性能监控已停止")
    
    def _monitor_loop(self):
        """监控循环"""
        while self.monitoring:
            try:
                # 获取系统性能指标
                cpu_percent = psutil.cpu_percent(interval=1)
                memory = psutil.virtual_memory()
                memory_percent = memory.percent
                
                # 获取GPU指标
                gpu_percent = 0
                gpu_memory_percent = 0
                if self.gpu_available:
                    try:
                        gpu_percent = torch.cuda.utilization(self.gpu_device)
                        gpu_memory = torch.cuda.memory_stats(self.gpu_device)
                        gpu_memory_percent = (gpu_memory['allocated_bytes.all.current'] / 
                                            gpu_memory['reserved_bytes.all.current']) * 100
                    except:
                        pass
                
                # 记录指标
                self.cpu_usage_history.append(cpu_percent)
                self.memory_usage_history.append(memory_percent)
                self.gpu_usage_history.append(gpu_percent)
                self.gpu_memory_history.append(gpu_memory_percent)
                
            except Exception as e:
                print(f"监控过程中出现错误: {e}")
            
            time.sleep(1)  # 每秒更新一次
    
    def record_frame(self, inference_time: float, detection_count: int, fps: float):
        """记录单帧的性能指标"""
        self.frame_count += 1
        self.total_detections += detection_count
        
        self.inference_time_history.append(inference_time)
        self.detection_count_history.append(detection_count)
        self.fps_history.append(fps)
    
    def get_current_stats(self) -> Dict:
        """获取当前性能统计"""
        if not self.fps_history:
            return {}
        
        stats = {
            'current_fps': self.fps_history[-1] if self.fps_history else 0,
            'avg_fps': np.mean(list(self.fps_history)),
            'min_fps': np.min(list(self.fps_history)),
            'max_fps': np.max(list(self.fps_history)),
            'current_inference_time': self.inference_time_history[-1] if self.inference_time_history else 0,
            'avg_inference_time': np.mean(list(self.inference_time_history)) if self.inference_time_history else 0,
            'current_detection_count': self.detection_count_history[-1] if self.detection_count_history else 0,
            'avg_detection_count': np.mean(list(self.detection_count_history)) if self.detection_count_history else 0,
            'total_frames': self.frame_count,
            'total_detections': self.total_detections,
            'runtime': time.time() - self.start_time
        }
        
        # 系统资源使用情况
        if self.cpu_usage_history:
            stats['current_cpu_usage'] = self.cpu_usage_history[-1]
            stats['avg_cpu_usage'] = np.mean(list(self.cpu_usage_history))
        
        if self.memory_usage_history:
            stats['current_memory_usage'] = self.memory_usage_history[-1]
            stats['avg_memory_usage'] = np.mean(list(self.memory_usage_history))
        
        if self.gpu_usage_history and self.gpu_available:
            stats['current_gpu_usage'] = self.gpu_usage_history[-1]
            stats['avg_gpu_usage'] = np.mean(list(self.gpu_usage_history))
        
        if self.gpu_memory_history and self.gpu_available:
            stats['current_gpu_memory_usage'] = self.gpu_memory_history[-1]
            stats['avg_gpu_memory_usage'] = np.mean(list(self.gpu_memory_history))
        
        return stats
    
    def print_stats(self):
        """打印当前性能统计"""
        stats = self.get_current_stats()
        if not stats:
            print("暂无性能数据")
            return
        
        print("\n" + "="*50)
        print("性能统计报告")
        print("="*50)
        
        # 帧率统计
        print(f"当前FPS: {stats['current_fps']:.1f}")
        print(f"平均FPS: {stats['avg_fps']:.1f}")
        print(f"最低FPS: {stats['min_fps']:.1f}")
        print(f"最高FPS: {stats['max_fps']:.1f}")
        
        # 推理时间统计
        print(f"当前推理时间: {stats['current_inference_time']*1000:.1f}ms")
        print(f"平均推理时间: {stats['avg_inference_time']*1000:.1f}ms")
        
        # 检测统计
        print(f"当前检测数量: {stats['current_detection_count']}")
        print(f"平均检测数量: {stats['avg_detection_count']:.1f}")
        print(f"总帧数: {stats['total_frames']}")
        print(f"总检测数: {stats['total_detections']}")
        
        # 系统资源统计
        if 'current_cpu_usage' in stats:
            print(f"当前CPU使用率: {stats['current_cpu_usage']:.1f}%")
            print(f"平均CPU使用率: {stats['avg_cpu_usage']:.1f}%")
        
        if 'current_memory_usage' in stats:
            print(f"当前内存使用率: {stats['current_memory_usage']:.1f}%")
            print(f"平均内存使用率: {stats['avg_memory_usage']:.1f}%")
        
        if 'current_gpu_usage' in stats:
            print(f"当前GPU使用率: {stats['current_gpu_usage']:.1f}%")
            print(f"平均GPU使用率: {stats['avg_gpu_usage']:.1f}%")
        
        if 'current_gpu_memory_usage' in stats:
            print(f"当前GPU内存使用率: {stats['current_gpu_memory_usage']:.1f}%")
            print(f"平均GPU内存使用率: {stats['avg_gpu_memory_usage']:.1f}%")
        
        print(f"运行时间: {stats['runtime']:.1f}秒")
        print("="*50)
    
    def save_stats(self, filepath: str):
        """保存性能统计到文件"""
        stats = self.get_current_stats()
        
        # 添加历史数据
        stats['fps_history'] = list(self.fps_history)
        stats['inference_time_history'] = list(self.inference_time_history)
        stats['detection_count_history'] = list(self.detection_count_history)
        stats['cpu_usage_history'] = list(self.cpu_usage_history)
        stats['memory_usage_history'] = list(self.memory_usage_history)
        stats['gpu_usage_history'] = list(self.gpu_usage_history)
        stats['gpu_memory_history'] = list(self.gpu_memory_history)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)
        
        print(f"性能统计已保存到: {filepath}")
    
    def plot_performance(self, save_path: str = None):
        """绘制性能图表"""
        if not self.fps_history:
            print("暂无性能数据可绘制")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('YOLOv8 性能监控报告', fontsize=16)
        
        # FPS图表
        axes[0, 0].plot(list(self.fps_history))
        axes[0, 0].set_title('FPS变化')
        axes[0, 0].set_ylabel('FPS')
        axes[0, 0].grid(True)
        
        # 推理时间图表
        if self.inference_time_history:
            axes[0, 1].plot([t*1000 for t in self.inference_time_history])
            axes[0, 1].set_title('推理时间变化')
            axes[0, 1].set_ylabel('时间 (ms)')
            axes[0, 1].grid(True)
        
        # 检测数量图表
        if self.detection_count_history:
            axes[1, 0].plot(list(self.detection_count_history))
            axes[1, 0].set_title('检测数量变化')
            axes[1, 0].set_ylabel('检测数量')
            axes[1, 0].grid(True)
        
        # 系统资源使用图表
        if self.cpu_usage_history:
            axes[1, 1].plot(list(self.cpu_usage_history), label='CPU')
            if self.gpu_usage_history and self.gpu_available:
                axes[1, 1].plot(list(self.gpu_usage_history), label='GPU')
            axes[1, 1].set_title('系统资源使用率')
            axes[1, 1].set_ylabel('使用率 (%)')
            axes[1, 1].legend()
            axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"性能图表已保存到: {save_path}")
        else:
            plt.show()
    
    def get_performance_summary(self) -> Dict:
        """获取性能摘要"""
        stats = self.get_current_stats()
        
        summary = {
            'performance_score': 0,
            'recommendations': []
        }
        
        # 计算性能评分 (0-100)
        score = 0
        
        # FPS评分 (40分)
        if stats['avg_fps'] >= 30:
            score += 40
        elif stats['avg_fps'] >= 20:
            score += 30
        elif stats['avg_fps'] >= 10:
            score += 20
        else:
            score += 10
        
        # 推理时间评分 (30分)
        avg_inference_ms = stats['avg_inference_time'] * 1000
        if avg_inference_ms <= 50:
            score += 30
        elif avg_inference_ms <= 100:
            score += 25
        elif avg_inference_ms <= 200:
            score += 20
        else:
            score += 10
        
        # 系统资源评分 (30分)
        if 'avg_cpu_usage' in stats and stats['avg_cpu_usage'] <= 80:
            score += 15
        else:
            score += 5
            summary['recommendations'].append("CPU使用率过高，建议优化或使用更强大的硬件")
        
        if 'avg_memory_usage' in stats and stats['avg_memory_usage'] <= 80:
            score += 15
        else:
            score += 5
            summary['recommendations'].append("内存使用率过高，建议增加内存或优化模型")
        
        summary['performance_score'] = score
        
        # 添加建议
        if stats['avg_fps'] < 20:
            summary['recommendations'].append("FPS较低，建议使用更小的模型或优化推理设置")
        
        if avg_inference_ms > 100:
            summary['recommendations'].append("推理时间较长，建议使用GPU加速或优化模型")
        
        if not summary['recommendations']:
            summary['recommendations'].append("系统性能良好，无需特别优化")
        
        return summary

def main():
    """主函数 - 用于测试性能监控器"""
    import argparse
    
    parser = argparse.ArgumentParser(description='性能监控测试')
    parser.add_argument('--duration', type=int, default=10, help='测试持续时间(秒)')
    parser.add_argument('--save', type=str, default=None, help='保存统计文件路径')
    parser.add_argument('--plot', type=str, default=None, help='保存图表路径')
    
    args = parser.parse_args()
    
    print("=== 性能监控器测试 ===")
    
    # 创建监控器
    monitor = PerformanceMonitor()
    
    # 开始监控
    monitor.start_monitoring()
    
    # 模拟性能数据
    print(f"模拟运行 {args.duration} 秒...")
    start_time = time.time()
    
    while time.time() - start_time < args.duration:
        # 模拟推理时间和检测结果
        inference_time = np.random.uniform(0.01, 0.1)  # 10-100ms
        detection_count = np.random.randint(0, 10)
        fps = 1.0 / inference_time
        
        monitor.record_frame(inference_time, detection_count, fps)
        
        # 每秒打印一次统计
        if int(time.time() - start_time) % 5 == 0 and int(time.time() - start_time) > 0:
            monitor.print_stats()
        
        time.sleep(0.1)  # 模拟100ms间隔
    
    # 停止监控
    monitor.stop_monitoring()
    
    # 打印最终统计
    monitor.print_stats()
    
    # 获取性能摘要
    summary = monitor.get_performance_summary()
    print(f"\n性能评分: {summary['performance_score']}/100")
    print("建议:")
    for rec in summary['recommendations']:
        print(f"  - {rec}")
    
    # 保存结果
    if args.save:
        monitor.save_stats(args.save)
    
    if args.plot:
        monitor.plot_performance(args.plot)

if __name__ == "__main__":
    main()
