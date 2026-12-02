import io
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from ultralytics import YOLO
from classificador_hierarquico import ClassificadorHierarquico

app = FastAPI(title="HYOLO Classification API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Em produção, restrinja ao domínio do seu site
    allow_methods=["POST"],
    allow_headers=["*"],
)

classificador = ClassificadorHierarquico()
classificador.load('/home/ubuntu/ml-engineering/final-project/siteHYOLO/modelos-hierarquico-small')


def executar_inferencia(image: Image.Image) -> dict:
    """Executa a inferência de classificação no modelo YOLO26-cls."""
    results = classificador.predict(image)

    return results


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")
    return executar_inferencia(image)