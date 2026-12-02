import io
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from ultralytics import YOLO

app = FastAPI(title="HYOLO Classification API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Em produção, restrinja ao domínio do seu site
    allow_methods=["POST"],
    allow_headers=["*"],
)

# Substitua pelo caminho do seu peso treinado (ex: "best.pt" ou "yolo26n-cls.pt")
model = YOLO("/home/ubuntu/ml-engineering/final-project/site/yolo-medium-familia/weights/best.pt")


def executar_inferencia(image: Image.Image) -> dict:
    """Executa a inferência de classificação no modelo YOLO26-cls."""
    results = model(image)
    result = results[0]

    top1_idx = int(result.probs.top1)
    class_name = result.names[top1_idx]
    confidence = float(result.probs.top1conf)

    return {
        "class_name": class_name,
        "confidence": round(confidence, 4),
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")
    return executar_inferencia(image)