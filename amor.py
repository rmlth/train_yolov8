from ultralytics import YOLO
import torch

if __name__ == '__main__':
    # 检查是否有可用的GPU
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 加载一个模型
    model = YOLO('yolov8n.yaml')  # 从YAML建立一个新模型
    model = YOLO('yolov8n.pt')  # 加载预训练模型（推荐用于训练）
    model = YOLO('yolov8n.yaml').load('yolov8n.pt')  # 从YAML建立并转移权重

    # 将模型移到GPU上
    model.to(device)

    # 训练模型
    results = model.train(data='armor.yaml', epochs=10, imgsz=320, device=device)

    # 评估模型
    results = model.val(device=device)
    metrics = results.box.map  # 获取mAP@0.5:0.95
    metrics = results.box.map50  # 获取mAP@0.5
