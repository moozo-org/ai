"""Tests de l'API : enregistrement du visage (POST /api/guest/events/{eventId}/face)."""
import cv2
import numpy as np
from fastapi.testclient import TestClient

from src.api import MAX_UPLOAD_SIZE_BYTES, app
from src.storage import face_repo

client = TestClient(app)

TEST_DATA_DIR = "test_data"


def _register_face(event_id, guest_id, path):
    with open(path, "rb") as selfie_file:
        return client.post(
            f"/api/guest/events/{event_id}/face",
            headers={"x-guest-id": guest_id},
            files={"selfie": selfie_file},
        )


def _upload_photo(event_id, guest_id, path):
    with open(path, "rb") as photo_file:
        return client.post(
            f"/api/guest/events/{event_id}/photos",
            headers={"x-guest-id": guest_id},
            files={"photo": photo_file},
        )


def _encode_jpeg(image):
    _, encoded = cv2.imencode(".jpg", image)
    return encoded.tobytes()


def test_register_face_with_single_face_succeeds():
    response = _register_face("evt-test", "guest-1", f"{TEST_DATA_DIR}/tom_hanks/000002.jpg")

    assert response.status_code == 201


def test_register_face_stores_embedding_for_guest():
    _register_face("evt-storage-test", "guest-2", f"{TEST_DATA_DIR}/tom_hanks/000002.jpg")

    stored_faces = face_repo.get_all("evt-storage-test")

    assert "guest-2" in stored_faces


def test_register_face_with_no_face_returns_400():
    blank_image = np.zeros((200, 200, 3), dtype="uint8")

    response = client.post(
        "/api/guest/events/evt-test/face",
        headers={"x-guest-id": "guest-1"},
        files={"selfie": ("blank.jpg", _encode_jpeg(blank_image), "image/jpeg")},
    )

    assert response.status_code == 400


def test_register_face_with_invalid_image_returns_400():
    response = client.post(
        "/api/guest/events/evt-test/face",
        headers={"x-guest-id": "guest-1"},
        files={"selfie": ("not-an-image.jpg", b"this is not a valid image", "image/jpeg")},
    )

    assert response.status_code == 400


def test_register_face_with_file_too_large_returns_400():
    oversized_bytes = b"\x00" * (MAX_UPLOAD_SIZE_BYTES + 1)

    response = client.post(
        "/api/guest/events/evt-test/face",
        headers={"x-guest-id": "guest-1"},
        files={"selfie": ("too_large.jpg", oversized_bytes, "image/jpeg")},
    )

    assert response.status_code == 400


def test_upload_photo_tags_enrolled_guest():
    _register_face("evt-identify-test", "guest-3", f"{TEST_DATA_DIR}/tom_hanks/000002.jpg")

    response = _upload_photo("evt-identify-test", "guest-3", f"{TEST_DATA_DIR}/tom_hanks/000004.jpg")

    assert response.status_code == 201
    assert "guest-3" in response.json()["taggedGuestIds"]


def test_upload_photo_does_not_tag_unenrolled_person():
    _register_face("evt-identify-test-2", "guest-4", f"{TEST_DATA_DIR}/tom_hanks/000002.jpg")

    response = _upload_photo("evt-identify-test-2", "guest-4", f"{TEST_DATA_DIR}/brad_pitt/000003.jpg")

    assert response.status_code == 201
    assert response.json()["taggedGuestIds"] == []


def test_upload_photo_with_no_enrolled_faces_returns_empty_tags():
    response = _upload_photo("evt-empty-gallery", "guest-5", f"{TEST_DATA_DIR}/tom_hanks/000002.jpg")

    assert response.status_code == 201
    assert response.json()["taggedGuestIds"] == []


def test_register_face_with_multiple_faces_returns_400():
    face_a = cv2.resize(cv2.imread(f"{TEST_DATA_DIR}/tom_hanks/000002.jpg"), (300, 300))
    face_b = cv2.resize(cv2.imread(f"{TEST_DATA_DIR}/brad_pitt/000003.jpg"), (300, 300))
    side_by_side = np.hstack([face_a, face_b])

    response = client.post(
        "/api/guest/events/evt-test/face",
        headers={"x-guest-id": "guest-1"},
        files={"selfie": ("two_faces.jpg", _encode_jpeg(side_by_side), "image/jpeg")},
    )

    assert response.status_code == 400
