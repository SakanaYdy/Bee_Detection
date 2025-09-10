import os
import cv2
import yaml
import torch
import numpy as np
from ultralytics import YOLO
import matplotlib.pyplot as plt


class BeeDetector:
    def __init__(self, model_size='s', device=None):
        """
        初始化蜜蜂检测器
        """
        self.model_size = model_size
        # 自动检测设备
        if device is None:
            self.device = '0' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device

        print(f"训练将使用设备: {self.device}")
        self.model = None

    def check_gpu_memory(self):
        """检查GPU内存"""
        if torch.cuda.is_available():
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
            free_memory = torch.cuda.memory_reserved(0) / 1024 ** 3
            print(f"GPU总内存: {gpu_memory:.2f} GB")
            print(f"GPU可用内存: {free_memory:.2f} GB")
            return gpu_memory
        return 0

    def create_dataset_yaml(self, data_dir, class_names):
        """
        创建正确的数据集配置文件
        根据你的目录结构：F:/4s/txcl/archive/
        """
        # 使用绝对路径
        base_path = os.path.abspath(data_dir)

        config = {
            'path': base_path,  # 数据集根目录 (archive文件夹)
            'train': 'train/images',  # 相对路径
            'val': 'valid/images',  # 相对路径
            'test': 'test/images',  # 测试集路径
            'names': {i: name for i, name in enumerate(class_names)},
            'nc': len(class_names)  # 类别数量
        }

        yaml_path = os.path.join('D:\BeeDetection', 'bee_dataset.yaml')
        with open(yaml_path, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, allow_unicode=True, sort_keys=False)

        print(f"数据集配置文件已创建: {yaml_path}")

        # 验证路径是否存在
        train_path = os.path.join(base_path, 'train', 'images')
        val_path = os.path.join(base_path, 'valid', 'images')
        print(f"训练集路径: {train_path} - 存在: {os.path.exists(train_path)}")
        print(f"验证集路径: {val_path} - 存在: {os.path.exists(val_path)}")

        if os.path.exists(train_path):
            print(f"训练图像数量: {len([f for f in os.listdir(train_path) if f.endswith(('.jpg', '.png', '.jpeg'))])}")
        if os.path.exists(val_path):
            print(f"验证图像数量: {len([f for f in os.listdir(val_path) if f.endswith(('.jpg', '.png', '.jpeg'))])}")

        return yaml_path

    def train(self, dataset_yaml, epochs=100, imgsz=640, batch=8):
        """训练YOLOv8模型"""
        print(f"\n开始训练YOLOv8{self.model_size}模型...")

        # 根据GPU内存调整批次大小
        gpu_memory = self.check_gpu_memory()
        if gpu_memory < 6:  # 3050Ti通常是4GB
            batch = min(batch, 8)
            print(f"检测到小显存GPU({gpu_memory:.1f}GB)，调整批次大小为: {batch}")

        # 加载预训练模型
        self.model = YOLO(f'yolov8{self.model_size}.pt')

        # 训练参数（针对3050Ti优化）
        train_args = {
            'data': dataset_yaml,
            'epochs': epochs,
            'imgsz': imgsz,
            'batch': batch,
            'device': self.device,
            'patience': 20,
            'lr0': 0.01,
            'amp': True,  # 自动混合精度，节省显存
            'workers': 4,
            'cos_lr': True,
            'save': True,
            'exist_ok': True,
            'project': 'bee_detection',
            'name': f'yolov8{self.model_size}_train',
        }

        # 开始训练
        results = self.model.train(**train_args)

        print("训练完成!")
        return results

    def predict(self, image_path, conf_threshold=0.5):
        """使用训练好的模型进行预测"""
        if self.model is None:
            # 尝试加载训练好的模型
            model_path = f'bee_detection/yolov8{self.model_size}_train/weights/best.pt'
            if os.path.exists(model_path):
                self.model = YOLO(model_path)
                print(f"已加载训练好的模型: {model_path}")
            else:
                print("请先训练模型!")
                return None

        results = self.model.predict(
            source=image_path,
            conf=conf_threshold,
            save=True,
            device=self.device,
            project='bee_detection',
            name=f'yolov8{self.model_size}_predict'
        )
        return results

    def evaluate(self, dataset_yaml):
        """评估模型性能"""
        if self.model is None:
            model_path = f'bee_detection/yolov8{self.model_size}_train/weights/best.pt'
            if os.path.exists(model_path):
                self.model = YOLO(model_path)
            else:
                print("请先训练模型!")
                return None

        metrics = self.model.val(data=dataset_yaml, device=self.device)

        if metrics:
            print(f"评估结果:")
            print(f"mAP50-95: {metrics.box.map:.4f}")
            print(f"mAP50: {metrics.box.map50:.4f}")
            print(f"mAP75: {metrics.box.map75:.4f}")
            print(f" Precision: {metrics.box.mp:.4f}")
            print(f" Recall: {metrics.box.mr:.4f}")

        return metrics


# 使用示例
if __name__ == "__main__":

    # CUDA状态检查
    print("=" * 50)
    print("CUDA状态检查:")
    print(f"PyTorch版本: {torch.__version__}")
    print(f"CUDA是否可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU数量: {torch.cuda.device_count()}")
        print(f"当前GPU: {torch.cuda.current_device()}")
        print(f"GPU名称: {torch.cuda.get_device_name(0)}")
        print(f"CUDA版本: {torch.version.cuda}")
    print("=" * 50)


    # 初始化检测器
    detector = BeeDetector(model_size='s')

    # 数据集配置 - 指向archive文件夹
    data_dir = 'D:\BeeDetection/bee'
    class_names = ['bee']  # 根据你的数据集调整类别名称

    print(f"数据集目录: {data_dir}")
    print(f"目录存在: {os.path.exists(data_dir)}")

    # 创建数据集配置文件
    dataset_yaml = detector.create_dataset_yaml(data_dir, class_names)

    # 开始训练
    results = detector.train(
        dataset_yaml=dataset_yaml,
        epochs=10,
        imgsz=640,
        batch=8
    )

    # 评估模型
    metrics = detector.evaluate(dataset_yaml)

    # 测试预测
    test_image_path = os.path.join(data_dir, 'valid', 'images')
    if os.path.exists(test_image_path):
        test_images = [f for f in os.listdir(test_image_path) if f.endswith(('.jpg', '.png', '.jpeg'))]
        if test_images:
            test_image = os.path.join(test_image_path, test_images[0])
            print(f"\n测试预测: {test_image}")
            prediction_results = detector.predict(test_image, conf_threshold=0.5)