import cv2
import numpy as np

DETECTOR_MODEL_PATH = "models/face_detection_yunet_2023mar.onnx"
RECOGNIZER_MODEL_PATH = "models/face_recognition_sface_2021dec.onnx"
COSINE_THRESHOLD = 0.363

class NoFaceDetectedError(Exception):
    """Levée quand aucun visage n'est détecté dans une image."""


class MultipleFacesDetectedError(Exception):
    """Levée quand plusieurs visages sont détectés alors qu'un seul est attendu."""

def create_detector():
    return cv2.FaceDetectorYN.create(DETECTOR_MODEL_PATH, "", (320, 320))

def create_recognizer():
    return cv2.FaceRecognizerSF.create(RECOGNIZER_MODEL_PATH, "")

def detect_faces(detector: cv2.FaceDetectorYN, image: np.ndarray):
    h, w = image.shape[:2]
    detector.setInputSize((w, h))
    _, faces = detector.detect(image)

    return faces if faces is not None else []

def detect_siongle_face(detector: cv2.FaceDetectorYN, image: np.ndarray):
    faces = detect_faces(detector, image)
    if len(faces) <= 0:
        raise NoFaceDetectedError()
    if len(faces) > 1:
        raise MultipleFacesDetectedError()
    
    return faces[0]

def get_embeding(recognizer: cv2.FaceRecognizerSF, image: np.ndarray, face_row: np.ndarray):
    aligned_face = recognizer.alignCrop(image, face_row)

    return recognizer.feature(aligned_face)

def get_similarity(recognizer: cv2.FaceRecognizerSF, embeding_a: np.ndarray, embeding_b: np.ndarray):
    return float(recognizer.match(embeding_a, embeding_b, cv2.FaceRecognizerSF_FR_COSINE))

def is_same_person(similarity_score):
    return similarity_score >= COSINE_THRESHOLD