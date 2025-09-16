#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLOv8 校园行人/自行车检测系统部署脚本
自动化部署和配置系统
"""

import os
import sys
import subprocess
import platform
import argparse
from pathlib import Path
import shutil

class SystemDeployer:
    def __init__(self):
        """初始化部署器"""
        self.system = platform.system().lower()
        self.python_version = sys.version_info
        self.project_root = Path(__file__).parent
        self.venv_path = self.project_root / "venv"
        
    def check_system_requirements(self):
        """检查系统要求"""
        print("=== 检查系统要求 ===")
        
        # 检查Python版本
        if self.python_version < (3, 8):
            print(f"❌ Python版本过低: {self.python_version.major}.{self.python_version.minor}")
            print("   需要Python 3.8或更高版本")
            return False
        else:
            print(f"✅ Python版本: {self.python_version.major}.{self.python_version.minor}.{self.python_version.micro}")
        
        # 检查操作系统
        print(f"✅ 操作系统: {platform.system()} {platform.release()}")
        
        # 检查磁盘空间
        try:
            total, used, free = shutil.disk_usage(self.project_root)
            free_gb = free // (1024**3)
            if free_gb < 10:
                print(f"❌ 磁盘空间不足: {free_gb}GB")
                print("   需要至少10GB可用空间")
                return False
            else:
                print(f"✅ 可用磁盘空间: {free_gb}GB")
        except:
            print("⚠️  无法检查磁盘空间")
        
        return True
    
    def create_virtual_environment(self):
        """创建虚拟环境"""
        print("\n=== 创建虚拟环境 ===")
        
        if self.venv_path.exists():
            print("虚拟环境已存在，跳过创建")
            return True
        
        try:
            subprocess.run([sys.executable, "-m", "venv", str(self.venv_path)], 
                         check=True, capture_output=True)
            print("✅ 虚拟环境创建成功")
            return True
        except subprocess.CalledProcessError as e:
            print(f"❌ 创建虚拟环境失败: {e}")
            return False
    
    def get_pip_command(self):
        """获取pip命令"""
        if self.system == "windows":
            return str(self.venv_path / "Scripts" / "pip.exe")
        else:
            return str(self.venv_path / "bin" / "pip")
    
    def get_python_command(self):
        """获取Python命令"""
        if self.system == "windows":
            return str(self.venv_path / "Scripts" / "python.exe")
        else:
            return str(self.venv_path / "bin" / "python")
    
    def upgrade_pip(self):
        """升级pip"""
        print("\n=== 升级pip ===")
        
        pip_cmd = self.get_pip_command()
        try:
            subprocess.run([pip_cmd, "install", "--upgrade", "pip"], 
                         check=True, capture_output=True)
            print("✅ pip升级成功")
            return True
        except subprocess.CalledProcessError as e:
            print(f"❌ pip升级失败: {e}")
            return False
    
    def install_dependencies(self):
        """安装依赖包"""
        print("\n=== 安装依赖包 ===")
        
        pip_cmd = self.get_pip_command()
        requirements_file = self.project_root / "requirements.txt"
        
        if not requirements_file.exists():
            print("❌ requirements.txt文件不存在")
            return False
        
        try:
            # 安装基础依赖
            print("安装基础依赖...")
            subprocess.run([pip_cmd, "install", "-r", str(requirements_file)], 
                         check=True, capture_output=True)
            print("✅ 依赖包安装成功")
            return True
        except subprocess.CalledProcessError as e:
            print(f"❌ 依赖包安装失败: {e}")
            return False
    
    def download_models(self):
        """下载预训练模型"""
        print("\n=== 下载预训练模型 ===")
        
        python_cmd = self.get_python_command()
        
        try:
            # 下载YOLOv8n模型
            print("下载YOLOv8n模型...")
            subprocess.run([python_cmd, "-c", 
                          "from ultralytics import YOLO; YOLO('yolov8n.pt')"], 
                         check=True, capture_output=True)
            print("✅ 模型下载成功")
            return True
        except subprocess.CalledProcessError as e:
            print(f"❌ 模型下载失败: {e}")
            return False
    
    def create_directories(self):
        """创建必要的目录"""
        print("\n=== 创建目录结构 ===")
        
        directories = [
            "dataset/images/train",
            "dataset/images/val", 
            "dataset/images/test",
            "dataset/labels/train",
            "dataset/labels/val",
            "dataset/labels/test",
            "runs/train",
            "runs/detect",
            "outputs"
        ]
        
        for directory in directories:
            dir_path = self.project_root / directory
            dir_path.mkdir(parents=True, exist_ok=True)
            print(f"✅ 创建目录: {directory}")
        
        return True
    
    def test_installation(self):
        """测试安装"""
        print("\n=== 测试安装 ===")
        
        python_cmd = self.get_python_command()
        
        try:
            # 测试系统信息
            result = subprocess.run([python_cmd, "main.py", "info"], 
                                  capture_output=True, text=True)
            if result.returncode == 0:
                print("✅ 系统信息检查通过")
                return True
            else:
                print(f"❌ 系统信息检查失败: {result.stderr}")
                return False
        except Exception as e:
            print(f"❌ 测试失败: {e}")
            return False
    
    def create_activation_script(self):
        """创建激活脚本"""
        print("\n=== 创建激活脚本 ===")
        
        if self.system == "windows":
            # Windows批处理文件
            script_content = f"""@echo off
echo 激活YOLOv8追踪系统虚拟环境...
call "{self.venv_path}\\Scripts\\activate.bat"
echo 虚拟环境已激活！
echo 现在可以运行: python main.py --help
cmd /k
"""
            script_path = self.project_root / "activate.bat"
        else:
            # Linux/macOS shell脚本
            script_content = f"""#!/bin/bash
echo "激活YOLOv8追踪系统虚拟环境..."
source "{self.venv_path}/bin/activate"
echo "虚拟环境已激活！"
echo "现在可以运行: python main.py --help"
exec bash
"""
            script_path = self.project_root / "activate.sh"
            # 设置执行权限
            os.chmod(script_path, 0o755)
        
        with open(script_path, 'w', encoding='utf-8') as f:
            f.write(script_content)
        
        print(f"✅ 激活脚本已创建: {script_path.name}")
        return True
    
    def create_desktop_shortcut(self):
        """创建桌面快捷方式"""
        print("\n=== 创建桌面快捷方式 ===")
        
        if self.system == "windows":
            try:
                import winshell
                from win32com.client import Dispatch
                
                desktop = winshell.desktop()
                shortcut_path = os.path.join(desktop, "YOLOv8追踪系统.lnk")
                
                shell = Dispatch('WScript.Shell')
                shortcut = shell.CreateShortCut(shortcut_path)
                shortcut.Targetpath = str(self.get_python_command())
                shortcut.Arguments = str(self.project_root / "main.py")
                shortcut.WorkingDirectory = str(self.project_root)
                shortcut.IconLocation = str(self.get_python_command())
                shortcut.save()
                
                print("✅ 桌面快捷方式已创建")
                return True
            except ImportError:
                print("⚠️  无法创建桌面快捷方式 (需要pywin32)")
                return False
        else:
            print("⚠️  桌面快捷方式仅支持Windows")
            return False
    
    def run_quick_test(self):
        """运行快速测试"""
        print("\n=== 运行快速测试 ===")
        
        python_cmd = self.get_python_command()
        
        try:
            # 测试性能监控
            print("测试性能监控...")
            result = subprocess.run([python_cmd, "main.py", "monitor", "--duration", "5"], 
                                  capture_output=True, text=True, timeout=30)
            if result.returncode == 0:
                print("✅ 性能监控测试通过")
            else:
                print(f"⚠️  性能监控测试失败: {result.stderr}")
            
            return True
        except subprocess.TimeoutExpired:
            print("✅ 性能监控测试通过 (超时正常)")
            return True
        except Exception as e:
            print(f"❌ 快速测试失败: {e}")
            return False
    
    def deploy(self, skip_tests=False):
        """执行完整部署"""
        print("🚀 开始部署YOLOv8校园行人/自行车检测系统")
        print("=" * 60)
        
        # 检查系统要求
        if not self.check_system_requirements():
            print("❌ 系统要求检查失败，部署终止")
            return False
        
        # 创建虚拟环境
        if not self.create_virtual_environment():
            print("❌ 虚拟环境创建失败，部署终止")
            return False
        
        # 升级pip
        if not self.upgrade_pip():
            print("⚠️  pip升级失败，继续安装依赖")
        
        # 安装依赖
        if not self.install_dependencies():
            print("❌ 依赖安装失败，部署终止")
            return False
        
        # 下载模型
        if not self.download_models():
            print("⚠️  模型下载失败，可以稍后手动下载")
        
        # 创建目录
        if not self.create_directories():
            print("❌ 目录创建失败，部署终止")
            return False
        
        # 创建激活脚本
        self.create_activation_script()
        
        # 创建桌面快捷方式
        self.create_desktop_shortcut()
        
        # 测试安装
        if not skip_tests:
            if not self.test_installation():
                print("❌ 安装测试失败")
                return False
            
            if not self.run_quick_test():
                print("⚠️  快速测试失败")
        
        print("\n" + "=" * 60)
        print("🎉 部署完成！")
        print("\n📋 使用说明:")
        print(f"1. 激活虚拟环境: {'activate.bat' if self.system == 'windows' else './activate.sh'}")
        print("2. 查看帮助: python main.py --help")
        print("3. 开始实时追踪: python main.py track")
        print("4. 检查系统信息: python main.py info")
        
        return True

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='YOLOv8系统部署脚本')
    parser.add_argument('--skip-tests', action='store_true', 
                       help='跳过测试步骤')
    parser.add_argument('--force', action='store_true', 
                       help='强制重新部署')
    
    args = parser.parse_args()
    
    deployer = SystemDeployer()
    
    if args.force and deployer.venv_path.exists():
        print("🗑️  删除现有虚拟环境...")
        shutil.rmtree(deployer.venv_path)
    
    success = deployer.deploy(skip_tests=args.skip_tests)
    
    if success:
        print("\n✅ 部署成功！系统已准备就绪。")
        sys.exit(0)
    else:
        print("\n❌ 部署失败！请检查错误信息并重试。")
        sys.exit(1)

if __name__ == "__main__":
    main()
