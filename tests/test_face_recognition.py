"""Tests de la logique de détection/matching (algorithmes de reconnaissance faciale)."""
import cv2
import numpy as np
import pytest

from src.face_recognition import (
    MultipleFacesDetectedError,
    NoFaceDetectedError,
    create_detector,
    create_recognizer,
    detect_siongle_face,
    get_embeding,
    get_similarity,
    is_same_person,
)

TEST_DATA_DIR = "test_data"


@pytest.fixture(scope="module")
def detector():
    return create_detector()


@pytest.fixture(scope="module")
def recognizer():
    return create_recognizer()


def _load_embedding(detector, recognizer, path):
    image = cv2.imread(path)
    face = detect_siongle_face(detector, image)
    return get_embeding(recognizer, image, face)


def test_same_person_matches(detector, recognizer):
    embedding_a = _load_embedding(detector, recognizer, f"{TEST_DATA_DIR}/tom_hanks/000002.jpg")
    embedding_b = _load_embedding(detector, recognizer, f"{TEST_DATA_DIR}/tom_hanks/000004.jpg")

    score = get_similarity(recognizer, embedding_a, embedding_b)

    assert is_same_person(score)


def test_different_people_do_not_match(detector, recognizer):
    embedding_a = _load_embedding(detector, recognizer, f"{TEST_DATA_DIR}/tom_hanks/000002.jpg")
    embedding_b = _load_embedding(detector, recognizer, f"{TEST_DATA_DIR}/brad_pitt/000003.jpg")

    score = get_similarity(recognizer, embedding_a, embedding_b)

    assert not is_same_person(score)


def test_no_face_detected_raises(detector):
    blank_image = np.zeros((200, 200, 3), dtype="uint8")

    with pytest.raises(NoFaceDetectedError):
        detect_siongle_face(detector, blank_image)


def test_multiple_faces_detected_raises(detector):
    face_a = cv2.resize(cv2.imread(f"{TEST_DATA_DIR}/tom_hanks/000002.jpg"), (300, 300))
    face_b = cv2.resize(cv2.imread(f"{TEST_DATA_DIR}/brad_pitt/000003.jpg"), (300, 300))
    side_by_side = np.hstack([face_a, face_b])

    with pytest.raises(MultipleFacesDetectedError):
        detect_siongle_face(detector, side_by_side)
