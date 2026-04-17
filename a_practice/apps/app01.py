from a_practice.database import *
from fastapi import *
import os
from train import *
import torchvision
from pydantic import *
from PIL import Image
import io

#加载模型并用训练模型 tudui_9
model = Tudui()
model.load_state_dict(torch.load("tudui_9.pth"))
model.eval()

#图片预处理
transform = torchvision.transforms.Compose([
    torchvision.transforms.Resize((32,32)),
    torchvision.transforms.ToTensor()
])

os.makedirs("imgs", exist_ok=True)

classes = ["飞机", "汽车", "鸟", "猫", "鹿", "狗", "青蛙", "马", "船", "卡车"]


def get_session():
    with Session() as session:
        yield session


app01 = APIRouter()

@app01.post("/predict")
def predict(file:UploadFile = File(...), db:Session = Depends(get_session)):
    file_bytes = file.file.read()   #  把读取图片的二进制内容存到file_bytes里 从二进制流变成完整的数据，而file.file和生成器一样 只能遍历一次
    img = Image.open(io.BytesIO(file_bytes)).convert("RGB")   #   从内存里取file_bytes并打开
    img = transform(img).unsqueeze(0)  # 加个batch_size维度并设置为 1
    with torch.no_grad():
        outputs = model(img)

    idx = outputs.argmax(1).item()
    name = classes[idx]

    #   提取图片信息
    filename = file.filename
    pth = os.path.join("imgs", filename)
    type = os.path.splitext(filename)[-1]
    result = name

    with open(pth, "wb") as f:
        # for line in file.file:
        #     f.write(line)
        f.write(file_bytes)

    res = Img(
        filename=filename,
        pth=pth,
        type=type,
        result=result
    )

    db.add(res)
    db.commit()

    return {
        "msg": "上传成功",
        "filename": filename,
        "pth": pth,
        "分类结果": result
    }





