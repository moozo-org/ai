"""Tests de l'API : consultation des photos (GET .../photos et GET .../photos/{photoId})."""
from fastapi.testclient import TestClient

from src.api import app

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


def test_list_photos_filter_tagged_returns_only_photos_with_guest():
    _register_face("evt-list-test", "guest-tagged", f"{TEST_DATA_DIR}/tom_hanks/000002.jpg")
    _upload_photo("evt-list-test", "uploader", f"{TEST_DATA_DIR}/tom_hanks/000004.jpg")
    _upload_photo("evt-list-test", "uploader", f"{TEST_DATA_DIR}/brad_pitt/000003.jpg")

    response = client.get(
        "/api/guest/events/evt-list-test/photos",
        headers={"x-guest-id": "guest-tagged"},
        params={"filter": "tagged"},
    )

    assert response.status_code == 200
    photos = response.json()
    assert len(photos) == 1
    assert "guest-tagged" in photos[0]["taggedGuestIds"]


def test_list_photos_filter_mine_returns_only_own_uploads():
    _upload_photo("evt-list-mine-test", "uploader-a", f"{TEST_DATA_DIR}/tom_hanks/000002.jpg")
    _upload_photo("evt-list-mine-test", "uploader-b", f"{TEST_DATA_DIR}/brad_pitt/000003.jpg")

    response = client.get(
        "/api/guest/events/evt-list-mine-test/photos",
        headers={"x-guest-id": "uploader-a"},
        params={"filter": "mine"},
    )

    assert response.status_code == 200
    assert len(response.json()) == 1


def test_list_photos_filter_by_guest_id_query_param():
    _register_face("evt-list-guestid-test", "guest-x", f"{TEST_DATA_DIR}/tom_hanks/000002.jpg")
    _upload_photo("evt-list-guestid-test", "uploader", f"{TEST_DATA_DIR}/tom_hanks/000004.jpg")

    response = client.get(
        "/api/guest/events/evt-list-guestid-test/photos",
        headers={"x-guest-id": "uploader"},
        params={"guestId": "guest-x"},
    )

    assert response.status_code == 200
    assert len(response.json()) == 1


def test_list_photos_with_no_filter_returns_only_my_photos():
    _register_face("evt-list-default-test", "guest-tagged", f"{TEST_DATA_DIR}/tom_hanks/000002.jpg")
    _upload_photo("evt-list-default-test", "uploader-a", f"{TEST_DATA_DIR}/tom_hanks/000004.jpg")
    _upload_photo("evt-list-default-test", "uploader-b", f"{TEST_DATA_DIR}/brad_pitt/000003.jpg")

    response = client.get(
        "/api/guest/events/evt-list-default-test/photos",
        headers={"x-guest-id": "guest-tagged"},
    )

    assert response.status_code == 200
    photos = response.json()
    assert len(photos) == 1
    assert "guest-tagged" in photos[0]["taggedGuestIds"]


def test_get_photo_returns_image_bytes():
    upload_response = _upload_photo("evt-get-photo-test", "uploader", f"{TEST_DATA_DIR}/tom_hanks/000002.jpg")
    photo_id = upload_response.json()["photoId"]

    response = client.get(
        f"/api/guest/events/evt-get-photo-test/photos/{photo_id}",
        headers={"x-guest-id": "uploader"},
    )

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    with open(f"{TEST_DATA_DIR}/tom_hanks/000002.jpg", "rb") as original_file:
        assert response.content == original_file.read()


def test_get_photo_unknown_id_returns_404():
    response = client.get(
        "/api/guest/events/evt-get-photo-test/photos/does-not-exist",
        headers={"x-guest-id": "uploader"},
    )

    assert response.status_code == 404


def test_get_photo_wrong_event_returns_404():
    upload_response = _upload_photo("evt-get-photo-real-event", "uploader", f"{TEST_DATA_DIR}/tom_hanks/000002.jpg")
    photo_id = upload_response.json()["photoId"]

    response = client.get(
        f"/api/guest/events/evt-other-event/photos/{photo_id}",
        headers={"x-guest-id": "uploader"},
    )

    assert response.status_code == 404


def test_get_photo_without_guest_header_is_rejected():
    upload_response = _upload_photo("evt-get-photo-no-header-test", "uploader", f"{TEST_DATA_DIR}/tom_hanks/000002.jpg")
    photo_id = upload_response.json()["photoId"]

    response = client.get(f"/api/guest/events/evt-get-photo-no-header-test/photos/{photo_id}")

    assert response.status_code == 422


def test_get_photo_as_uninvolved_guest_returns_404():
    upload_response = _upload_photo("evt-get-photo-uninvolved-test", "uploader", f"{TEST_DATA_DIR}/tom_hanks/000002.jpg")
    photo_id = upload_response.json()["photoId"]

    response = client.get(
        f"/api/guest/events/evt-get-photo-uninvolved-test/photos/{photo_id}",
        headers={"x-guest-id": "someone-else"},
    )

    assert response.status_code == 404
