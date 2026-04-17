from sqlalchemy import *
from sqlalchemy.orm import *


engine = create_engine("sqlite:///img.db",echo=False)
class Base(DeclarativeBase):
        pass

class Img(Base):
    __tablename__ = "img"

    id: Mapped[int] = mapped_column(primary_key=True)
    filename: Mapped[str] = mapped_column(String(128),unique=False,nullable=False)
    type: Mapped[str] = mapped_column(String(128),nullable=False)
    pth: Mapped[str] = mapped_column(String(128),nullable=False)
    result: Mapped[str] = mapped_column(String(128),nullable=False)

    def __repr__(self):
        return f"图片id为：{self.id},图片名称为：{self.filename},图片类型为：{self.type},图片路径为：{self.pth},图片结果为：{self.result}"

Base.metadata.create_all(engine)
Session = sessionmaker(bind=engine)