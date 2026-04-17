from torch import nn
import torch

class Tudui(nn.Module):
    def __init__(self):
        super(Tudui,self).__init__()
        self.sequential = nn.Sequential(
            nn.Conv2d(3,32,kernel_size=5,stride=1,padding=2),  #    卷积操作， 提取特征（卷积核，步长，扩大）
            nn.BatchNorm2d(32), # 批量归一化层 方便计算
            nn.ReLU(),#  激活函数， 变成非线性把小于零的数变成零
            nn.MaxPool2d(2),#  最大池化， 只保留最显著、最强的特征
            nn.Conv2d(32,32,5,1,2),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32,64,5,1,2),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(), # 展平， 把3维数据拉成一维方便全连接层计算
            nn.Linear(1024,64), #全连接层， 给图片打分类标签
            nn.ReLU(),
            nn.Dropout(0.5),# 训练时随机丢弃一半的神经元 提高泛化能力， 测试时不会丢弃，防止过拟合
            nn.Linear(64,10) #  得到十个输出  代表的是分数
        )

    def forward(self,x):
        x = self.sequential(x)
        return x

if __name__=="__main__":
    tudui=Tudui()
    input=tudui(torch.ones((64,3,32,32)))
    print(input.shape)
