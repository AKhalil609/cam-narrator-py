from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict
import time
import math


@dataclass
class Det:
    cls: str
    conf: float
    xyxy: Tuple[int, int, int, int]  # x1,y1,x2,y2


def iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    iw = max(0, inter_x2 - inter_x1)
    ih = max(0, inter_y2 - inter_y1)
    inter = iw * ih
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


class EventEngine:
    """
    MVP events:
    - ENTER_ROOM: person appears after being absent
    - DROP_FLOOR: a non-person object appears in the floor zone and persists briefly
    - PHONE_NEAR_EAR: a detected phone is close to either ear for a short streak
    """

    def __init__(self, frame_w: int, frame_h: int):
        self.w = frame_w
        self.h = frame_h

        self.person_present = False
        self.last_person_seen_at = 0.0

        # bottom 30% = "floor zone"
        self.floor_y = int(self.h * 0.70)

        self.recent_floor_objs: Dict[int, Dict] = {}
        self.next_id = 1

        self.last_event_at: Dict[str, float] = {}

        # PHONE_NEAR_EAR state
        self.phone_near_ear_frames = 0

    def _cooldown(self, name: str, seconds: float) -> bool:
        now = time.time()
        last = self.last_event_at.get(name, 0.0)
        if now - last < seconds:
            return False
        self.last_event_at[name] = now
        return True

    def update_basic_events(self, dets: List[Det]) -> Optional[str]:
        """
        Existing events: ENTER_ROOM + DROP_FLOOR
        """
        now = time.time()

        persons = [d for d in dets if d.cls == "person" and d.conf >= 0.4]
        non_persons = [d for d in dets if d.cls != "person" and d.conf >= 0.35]

        # ENTER_ROOM
        if persons:
            self.last_person_seen_at = now
            if not self.person_present:
                self.person_present = True
                if self._cooldown("ENTER_ROOM", 5.0):
                    return "Someone entered the room."
        else:
            if self.person_present and (now - self.last_person_seen_at) > 1.0:
                self.person_present = False

        # DROP_FLOOR (simple)
        floor_candidates = []
        for d in non_persons:
            x1, y1, x2, y2 = d.xyxy
            if y2 >= self.floor_y:
                floor_candidates.append(d)

        # Match by IoU / create new IDs
        for d in floor_candidates:
            best_id = None
            best_i = 0.0
            for oid, info in self.recent_floor_objs.items():
                score = iou(d.xyxy, info["xyxy"])
                if score > best_i:
                    best_i = score
                    best_id = oid

            if best_id is not None and best_i > 0.3:
                info = self.recent_floor_objs[best_id]
                info["xyxy"] = d.xyxy
                info["last_seen"] = now
                info["seen_count"] += 1
            else:
                oid = self.next_id
                self.next_id += 1
                self.recent_floor_objs[oid] = {
                    "xyxy": d.xyxy,
                    "first_seen": now,
                    "last_seen": now,
                    "seen_count": 1,
                }

        # purge stale
        stale = [
            oid
            for oid, info in self.recent_floor_objs.items()
            if now - info["last_seen"] > 1.5
        ]
        for oid in stale:
            del self.recent_floor_objs[oid]

        # trigger drop (new + persists briefly)
        for oid, info in list(self.recent_floor_objs.items()):
            age = now - info["first_seen"]
            if age < 1.2 and info["seen_count"] >= 4:
                if self._cooldown("DROP_FLOOR", 4.0):
                    del self.recent_floor_objs[oid]
                    return "Something dropped on the floor."

        return None

    def update_phone_near_ear(
        self,
        phone_dets: List[Det],
        left_ear_xy: Optional[Tuple[int, int]],
        right_ear_xy: Optional[Tuple[int, int]],
    ) -> Optional[str]:
        """
        Trigger when a detected phone is close to either ear for several frames.
        """
        if (left_ear_xy is None and right_ear_xy is None) or not phone_dets:
            self.phone_near_ear_frames = 0
            return None

        # pick most confident phone
        phone = max(phone_dets, key=lambda d: d.conf)
        x1, y1, x2, y2 = phone.xyxy
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        # threshold as a fraction of frame size (tweak if needed)
        thresh = int(min(self.w, self.h) * 0.14)

        def dist(a: Tuple[int, int], b: Tuple[int, int]) -> float:
            return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)

        near = False
        if left_ear_xy is not None and dist((cx, cy), left_ear_xy) < thresh:
            near = True
        if right_ear_xy is not None and dist((cx, cy), right_ear_xy) < thresh:
            near = True

        if near:
            self.phone_near_ear_frames += 1
        else:
            self.phone_near_ear_frames = 0

        # require a short streak to avoid flicker
        if self.phone_near_ear_frames >= 6:
            self.phone_near_ear_frames = 0
            if self._cooldown("PHONE_NEAR_EAR", 6.0):
                return "Phone near ear."
        return None
