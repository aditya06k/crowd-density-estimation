from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse
import shutil
from pathlib import Path
from .models.cnn_stub import CNNModel
from .models.self_onn_stub import SelfONNModel
from .utils import prepare_image, save_heatmap_dummy
import uuid

router = APIRouter()

UPLOAD_DIR = Path(__file__).parent.parent / 'uploads'
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# instantiate models (stubs)
cnn = CNNModel()
self_onn = SelfONNModel()

@router.get('/status')
async def status():
    return {"status":"ok"}

@router.post('/process-image')
async def process_image(file: UploadFile = File(...), model_name: str = Form('cnn')):
    if file.content_type.split('/')[0] != 'image':
        raise HTTPException(status_code=400, detail='Only image uploads supported for now')

    # save file
    unique_name = f"{uuid.uuid4().hex}_{file.filename}"
    out_path = UPLOAD_DIR / unique_name
    with out_path.open('wb') as f:
        shutil.copyfileobj(file.file, f)

    # load and pre-process
    img = prepare_image(str(out_path))

    # choose model
    if model_name == 'cnn':
        result = cnn.predict(img)
    else:
        result = self_onn.predict(img)

    # generate and save a dummy heatmap image (placeholder)
    heatmap_filename = save_heatmap_dummy(img, UPLOAD_DIR, unique_name)
    result['heatmap_url'] = f"/uploads/{heatmap_filename}"

    return JSONResponse({"filename": unique_name, "model": model_name, "result": result})
