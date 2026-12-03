"""
Сервис предсказаний, загружение production-модели из MLflow
"""

import io
import threading
import torch
import mlflow
import mlflow.pytorch

from fastapi import FastAPI, File, HTTPException, UploadFile
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from PIL import Image
from contextlib import asynccontextmanager

from dataset import evaluation_transform


MODEL_NAME = "cifar10-resnet18"
DEVICE = torch.device("cpu")
CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]

mlflow.set_tracking_uri("sqlite:///mlflow.db")
client = MlflowClient()

current = {"model": None, "version": None} # Текущая загруженная модель
lock = threading.Lock()


def get_production_version():
    try:
        return str(client.get_model_version_by_alias(MODEL_NAME, "production").version)
    except MlflowException:
        return None


def reload_if_new_version():
    version = get_production_version()
    if version is None or version == current["version"]:
        return False

    with lock:
        if version == current["version"]:
            return False
        model = mlflow.pytorch.load_model(
            f"models:/{MODEL_NAME}/{version}", map_location=DEVICE
        )
        model.eval()
        current["model"] = model
        current["version"] = version

    print(f"Loaded production model version {version}")
    return True


@asynccontextmanager
async def lifespan(app):
    reload_if_new_version()
    yield


app = FastAPI(title="CIFAR-10 prediction API", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "model_version": current["version"]}


@app.post("/reload")
def reload_model():
    reloaded = reload_if_new_version()
    return {"reloaded": reloaded, "model_version": current["version"]}


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    reload_if_new_version()

    model, version = current["model"], current["version"]
    if model is None:
        raise HTTPException(status_code=503, detail="No production model available yet")

    try:
        image = Image.open(io.BytesIO(file.file.read())).convert("RGB").resize((32, 32))
    except Exception:
        raise HTTPException(status_code=400, detail="File is not a valid image")

    tensor = evaluation_transform(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        probabilities = torch.softmax(model(tensor), dim=1)[0]

    confidence, class_id = probabilities.max(dim=0)
    return {
        "model_version": version,
        "predicted_class": CLASS_NAMES[class_id.item()],
        "class_id": class_id.item(),
        "confidence": round(confidence.item(), 4),
    }