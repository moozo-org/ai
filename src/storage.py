############### face storage
import numpy as np
import itertools
import time


class FaceStorage:
    def __init__(self):
        self.embedings_by_event = {}

    def save(self: FaceStorage, event_id: int, guest_id: int, embeding: np.ndarray):
        if event_id not in self.embedings_by_event:
            self.embedings_by_event[event_id] = {}

        self.embedings_by_event[event_id][guest_id] = embeding

    def get_all(self, event_id):
        return self.embedings_by_event.get(event_id, {})

face_repo = FaceStorage()


class PhotoRepo:
    def __init__(self):
        self.photos_by_id = {}
        self.id_counter = itertools.count(1)

    def save(self: PhotoRepo, event_id: int, uploader_guest_id, image_bytes, tagged_guest_ids):
        photo_id = str(next(self.id_counter))
        self.photos_by_id[photo_id] = {
            "photo_id": photo_id,
            "event_id": event_id,
            "uploader_guest_id": uploader_guest_id,
            "image_bytes": image_bytes,
            "tagged_guest_ids": tagged_guest_ids,
            "uploaded_at": time.time(),
        }
        return photo_id

    def get(self, photo_id):
        return self.photos_by_id.get(photo_id)

    def list_for_event(self, event_id):
        matching_photos = []
        for photo in self.photos_by_id.values():
            if photo["event_id"] == event_id:
                matching_photos.append(photo)

        return sorted(matching_photos, key=lambda photo: photo["uploaded_at"], reverse=True)


photo_repo = PhotoRepo()
