import base64
import io
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from ultralytics import YOLO

app = FastAPI(title="HYOLO Inference API")

# Permite requisições do frontend servido pelo Apache
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Em produção, restrinja ao domínio do seu site
    allow_methods=["POST"],
    allow_headers=["*"],
)

# Carrega o modelo treinado uma única vez ao iniciar o servidor
model = YOLO("/home/ubuntu/ml-engineering/final-project/site/yolo-medium-familia/weights/best.pt")


def executar_inferencia(image: Image.Image) -> dict:
    """Função Python que executa a inferência no modelo YOLO."""
    results = model(image)
    result = results[0]

    # Extrai classes e níveis de confiança detectados
    detections = []
    for box in result.boxes:
        cls_id = int(box.cls[0])
        detections.append({
            "class_name": model.names[cls_id],
            "confidence": round(float(box.conf[0]), 4),
        })

    # Gera a imagem com bounding boxes (converte BGR do OpenCV para RGB)
    annotated_rgb = result.plot()[..., ::-1]
    annotated_img = Image.fromarray(annotated_rgb)

    buffer = io.BytesIO()
    annotated_img.save(buffer, format="JPEG", quality=90)
    img_base64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

    return {
        "image": img_base64,
        "detections": detections,
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")
    return executar_inferencia(image)