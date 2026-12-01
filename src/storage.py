import numpy as np

class FaceStorage:
    def __init__(self):
        self._embedings_by_event = {}

    def save(self: FaceStorage, event_id: int, guest_id: int, embeding: np.ndarray):
        if event_id not in self._embedings_by_event:
            self._embedings_by_event[event_id] = {}

        self._embedings_by_event[event_id][guest_id] = embeding

    def get_all(self, event_id):
        return self._embedings_by_event.get(event_id, {})

face_repo = FaceStorage()