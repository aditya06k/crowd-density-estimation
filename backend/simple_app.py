from fastapi import FastAPI
import time

app = FastAPI()

@app.get("/test")
async def test():
    return {"message": "it works", "time": time.time()}
