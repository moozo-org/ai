import cv2
import numpy as np
from fastapi import FastAPI, File, Header, HTTPException, Query, UploadFile
from fastapi.responses import Response

import src.face_recognition as face_recognition
from src.storage import face_repo, photo_repo



app = FastAPI()
detector = face_recognition.create_detector()
recognizer = face_recognition.create_recognizer()

def decode_image(img_bytes):
    array = np.frombuffer(img_bytes, dtype="uint8")
    return cv2.imdecode(array, cv2.IMREAD_COLOR)

@app.post("/api/guest/events/{event_id}/face", status_code=201)
async def register_face(event_id: str, selfie: UploadFile = File(...), x_guest_id: str = Header(...)):
    img = decode_image(await selfie.read())
    try:
        face = face_recognition.detect_siongle_face(detector, img)
    except face_recognition.NoFaceDetectedError:
        raise HTTPException(status_code=400, detail="no face detected")
    except face_recognition.MultipleFacesDetectedError:
        raise HTTPException(status_code=400, detail="multiple face detected")

    embeding = face_recognition.get_embeding(recognizer, img, face)
    face_repo.save(event_id, x_guest_id, embeding)

    return {"status": "face saved"}

@app.post("/api/guest/events/{event_id}/photos", status_code=201)
async def upload_photo(event_id: str, photo: UploadFile = File(...), x_guest_id: str = Header(...)):
    img_bytes = await photo.read()
    img = decode_image(img_bytes)

    saved_faces = face_repo.get_all(event_id)
    faces_in_photo = face_recognition.detect_faces(detector, img)

    tagged_guest_ids = []
    for face in faces_in_photo:
        embedding = face_recognition.get_embedding(recognizer, img, face)
        for guest_id, enrolled_embedding in saved_faces.items():
            score = face_recognition.get_similarity(recognizer, embedding, enrolled_embedding)
            if face_recognition.is_same_person(score):
                tagged_guest_ids.append(guest_id)
                break

    photo_id = photo_repo.save(event_id, x_guest_id, img_bytes, tagged_guest_ids)

    return {"photoId": photo_id, "status": "photo uploaded", "taggedGuestIds": tagged_guest_ids}

@app.get("/api/guest/events/{event_id}/photos")
async def list_photos(event_id: str, x_guest_id: str = Header(...), filter_: str | None = Query(default=None, alias="filter"), guest_id: str | None = Query(default=None, alias="guestId")):
    photos = photo_repo.list_for_event(event_id)

    if filter_ == "mine":
        photos = [photo for photo in photos if photo["uploader_guest_id"] == x_guest_id]
    elif filter_ == "tagged":
        photos = [photo for photo in photos if x_guest_id in photo["tagged_guest_ids"]]
    elif guest_id is not None:
        photos = [photo for photo in photos if guest_id in photo["tagged_guest_ids"]]

    return [
        {"photoId": photo["photo_id"], "taggedGuestIds": photo["tagged_guest_ids"], "uploadedAt": photo["uploaded_at"]}
        for photo in photos
    ]

@app.get("/api/guest/events/{event_id}/photos/{photo_id}")
async def get_photo(event_id: str, photo_id: str):
    photo = photo_repo.get(photo_id)
    if photo is None or photo["event_id"] != event_id:
        raise HTTPException(status_code=404, detail="Photo non trouvée")
    return Response(content=photo["image_bytes"], media_type="image/jpeg")
