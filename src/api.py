import cv2
import numpy as np
from fastapi import FastAPI, File, Header, HTTPException, UploadFile

import src.face_recognition as face_recognition
from src.storage import face_repo

app = FastAPI()
detector = face_recognition.create_detector()
recognizer = face_recognition.create_recognizer()

MAX_UPLOAD_SIZE_BYTES = 10 * 1024 * 1024

def decode_image(img_bytes):
    array = np.frombuffer(img_bytes, dtype="uint8")
    return cv2.imdecode(array, cv2.IMREAD_COLOR)

@app.post("/api/guest/events/{event_id}/face", status_code=201)
async def register_face(event_id: str, selfie: UploadFile = File(...), x_guest_id: str = Header(...)):
    selfie_bytes = await selfie.read()
    if len(selfie_bytes) > MAX_UPLOAD_SIZE_BYTES:
        raise HTTPException(status_code=400, detail="file too large")

    img = decode_image(selfie_bytes)
    if img is None:
        raise HTTPException(status_code=400, detail="invalid image")

    try:
        face = face_recognition.detect_siongle_face(detector, img)
    except face_recognition.NoFaceDetectedError:
        raise HTTPException(status_code=400, detail="no face detected")
    except face_recognition.MultipleFacesDetectedError:
        raise HTTPException(status_code=400, detail="multiple face detected")

    embeding = face_recognition.get_embeding(recognizer, img, face)
    face_repo.save(event_id, x_guest_id, embeding)

    return {"msg": "face saved"}