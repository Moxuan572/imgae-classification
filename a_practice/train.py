import torchvision
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from model import *

if __name__ == "__main__":
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # 相对路径并且transfrom=torchvision.transforms.ToTensor()把PIL图像转化为tensor张量的数据集，并且归一化像素值
    train_data = torchvision.datasets.CIFAR10("dataset",train=True,transform=torchvision.transforms.ToTensor())
    test_data = torchvision.datasets.CIFAR10("dataset",train=False,transform=torchvision.transforms.ToTensor())

    train_data_size = len(train_data)
    test_data_size = len(test_data)
    print(f"xunlianji:{train_data_size}")

    #   加载数据集  一组64张  shuffle= ture把它每次打乱
    train_dataloader=DataLoader(train_data,batch_size=64,shuffle=True)
    test_dataloader=DataLoader(test_data,batch_size=64,shuffle=False)

    # 交叉熵损失函数
    tudui = Tudui()
    loss_fn = nn.CrossEntropyLoss()

    #优化器
    learning_rate = 1e-1
    #  梯度下降算法，配置好梯度下降工具
    optimizer=torch.optim.SGD(tudui.parameters(),lr=learning_rate)

    #设置训练网络的一些参数
    #记录训练的次数
    total_train_step = 0

    #记录测试次数
    total_test_step = 0

    #训练轮数
    epoch=10

    #添加tensorboard
    writer = SummaryWriter("logs_train")
    for i in range(epoch):
        print(f"--------第{i+1}轮开始------------")
        #训练步骤开始
        tudui.train()  # 开启训练模型
        train_total_loss = 0.0

        for data in train_dataloader:
            imgs,targets=data
            outputs = tudui(imgs)
            loss = loss_fn(outputs,targets)

            #优化器优化模型
            optimizer.zero_grad() # 清空上层梯度
            loss.backward() # 反向传播 计算所有梯度和
            optimizer.step() # 更新优化器

            train_total_loss += loss.item()
            #训练次数
            total_train_step+=1
            if total_train_step%100==0:
                print(f"训练次数:{total_train_step},loss:{loss}")
                writer.add_scalar("train_loss",loss.item(),total_train_step)
        train_avg_loss = train_total_loss / len(train_dataloader)
        print(f"第{i + 1}轮训练集平均损失：{train_avg_loss:.4f}")

        #测试
        tudui.eval() # 开启测试模型
        total_test_loss = 0
        total_accuracy = 0
        with torch.no_grad(): # 梯度不变 就用这个梯度来计算得分
            for data in test_dataloader:
                imgs,targets = data
                outputs = tudui(imgs)
                loss = loss_fn(outputs,targets)
                total_test_loss += loss.item()
                accuracy = (outputs.argmax(1) == targets).sum() # argmax拿最大值的索引值，也就是多维数据的第二个参数里的最大数据
                total_accuracy += accuracy
        test_avg_loss = total_test_loss / len(test_dataloader)
        print(total_test_loss)
        print(f"第{i + 1}轮测试集平均损失：{test_avg_loss:.4f}")
        print(f"整体测试集上的正确率：{total_accuracy/test_data_size}")
        writer.add_scalar("test_loss",total_test_loss, total_test_step)
        writer.add_scalar("test_accuracy",total_accuracy/test_data_size, total_test_step)
        total_test_step += 1
        torch.save(tudui.state_dict(),f"tudui_{i}.pth") #  state_dict():只保存我测试模型的参数   f"tudui_{i}.pth":这是文件名
    writer.close()

