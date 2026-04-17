# 📸 图像分类项目 - Image Classification
基于 PyTorch 实现的深度学习图像分类完整项目，包含模型训练、验证、推理、数据集加载、模型保存与加载，保留 app01 目录下的推理权重文件，可直接运行。
## ✨ 项目功能
- 支持 CIFAR10 等常见图像分类数据集
- 提供完整训练/测试/推理流程
- 支持自定义模型、预训练模型
- 支持模型保存、加载、断点续训
- 包含数据增强、数据集加载、损失函数、优化器等完整模块
- 支持 TensorBoard 日志可视化
## 🛠️ 技术栈
- Python 3.9+
- PyTorch
- TorchVision
- NumPy
- Matplotlib
- TensorBoard
## 📁 项目结构
```
a_practice/
├── app01/             # 存放推理用的权重文件
├── dataset/           # 数据集相关
├── model.py           # 模型定义
├── train.py           # 训练脚本
├── test_.py           # 测试脚本
├── dataloader.py      # 数据加载
├── read_data.py       # 读取数据工具
└── ...                # 其他学习与工具代码
```
## 🚀 快速开始
### 1. 安装依赖
```bash
pip install torch torchvision numpy matplotlib tensorboard
```
### 2. 训练模型
```bash
python train.py
```
### 3. 测试模型
```bash
python test_.py
```
### 4. 模型推理
项目已将推理所需权重保存在 app01/ 目录下，可直接加载使用。
## 📌 核心文件说明
- model.py — 模型结构定义
- train.py — 模型训练主程序
- dataloader.py — 数据集加载与预处理
- app01/xxx.pth — 推理权重文件
- dataset/ — 数据集配置文件
## 🎯 支持模型
- 自定义卷积神经网络
- VGG
- 其他自定义网络结构
## 📊 数据集
本项目支持：
- CIFAR-10
- 自定义分类数据集
## 📝 使用说明
1. 配置数据集路径
2. 运行 train.py 开始训练
3. 训练完成后权重自动保存
4. 使用 test_.py 进行模型评估
5. 使用 app01 目录下的权重进行推理部署
6. 把tudui（0-9）上传了，如果需要自己运行的话可以删掉运行一下train.py来自己得到权重文件，并将tutui9放到app01下
