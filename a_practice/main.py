from apps.app01 import app01
import uvicorn
from fastapi import FastAPI



# 1.  FastAPI app
app = FastAPI()
app.include_router(app01,tags=["图片分类"])


if __name__ == "__main__":
    uvicorn.run("main:app",host="127.0.0.1",port=8080,reload=False)