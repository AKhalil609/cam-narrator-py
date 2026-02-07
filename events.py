# /Users/ahmedhegab/cam-narrator/events.py

from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict
import time
import math


@dataclass
class Det:
    cls: str
    conf: float
    xyxy: Tuple[int, int, int, int]  # x1,y1,x2,y2


Point = Tuple[int, int]


class EventEngine:
    """
    Events:
    - ENTER_ROOM
    - PHONE_ACTIVITY (your rules):
        1) Phone call  -> phone near either ear (but only if phone is in head region)
        2) Typing      -> phone NOT near ear AND two hands near phone
        3) Scrolling   -> phone NOT near ear AND one hand near phone

    Key change:
    - Event text returned from this engine is now *Arabic* so the LLM receives
      a natural Arabic event description (instead of English like "Phone call."),
      which greatly improves the Egyptian-mom response quality.
    """

    def __init__(self, frame_w: int, frame_h: int):
        self.w = frame_w
        self.h = frame_h

        self.person_present = False
        self.last_person_seen_at = 0.0

        self.last_event_at: Dict[str, float] = {}

        # Debounce states to avoid spamming
        self._phone_state: str = "none"  # "call" | "typing" | "scrolling" | "none"

    def _cooldown(self, name: str, seconds: float) -> bool:
        now = time.time()
        last = self.last_event_at.get(name, 0.0)
        if now - last < seconds:
            return False
        self.last_event_at[name] = now
        return True

    @staticmethod
    def _dist(a: Point, b: Point) -> float:
        return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)

    @staticmethod
    def _bbox_center(xyxy: Tuple[int, int, int, int]) -> Point:
        x1, y1, x2, y2 = xyxy
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    @staticmethod
    def _point_to_bbox_dist(p: Point, xyxy: Tuple[int, int, int, int]) -> float:
        """
        Distance from point to a rectangle (0 if inside).
        More reliable than point->bbox-center.
        """
        px, py = p
        x1, y1, x2, y2 = xyxy

        # clamp point to box
        cx = min(max(px, x1), x2)
        cy = min(max(py, y1), y2)

        dx = px - cx
        dy = py - cy
        return math.sqrt(dx * dx + dy * dy)

    def update_basic_events(self, dets: List[Det]) -> Optional[str]:
        now = time.time()
        persons = [d for d in dets if d.cls == "person" and d.conf >= 0.4]

        if persons:
            self.last_person_seen_at = now
            if not self.person_present:
                self.person_present = True
                if self._cooldown("ENTER_ROOM", 5.0):
                    # Arabic event text (Egyptian friendly)
                    return "حد دخل الأوضة."
        else:
            if self.person_present and (now - self.last_person_seen_at) > 1.0:
                self.person_present = False

        return None

    def update_phone_activity(
        self,
        phone_dets: List[Det],
        pose_pts: Dict[str, Optional[Point]],
    ) -> Optional[str]:
        if not phone_dets:
            self._phone_state = "none"
            return None

        # Pose points
        le = pose_pts.get("left_ear")
        re = pose_pts.get("right_ear")
        ls = pose_pts.get("left_shoulder")
        rs = pose_pts.get("right_shoulder")

        # "hands": wrist preferred, index fallback (because wrists often disappear)
        left_hand = pose_pts.get("left_wrist") or pose_pts.get("left_index")
        right_hand = pose_pts.get("right_wrist") or pose_pts.get("right_index")

        # Best phone detection
        phone = max(phone_dets, key=lambda d: d.conf)
        phone_xyxy = phone.xyxy
        phone_center = self._bbox_center(phone_xyxy)
        x1, y1, x2, y2 = phone_xyxy

        # Scale thresholds by shoulder width if possible
        if ls is not None and rs is not None:
            shoulder_w = self._dist(ls, rs)

            # Ear threshold must be tight
            ear_thresh = shoulder_w * 0.60

            # Hands can be more forgiving
            hand_thresh = shoulder_w * 1.80

            # Head region logic: phone must be above shoulders-ish
            shoulder_top_y = min(ls[1], rs[1])
        else:
            base = min(self.w, self.h)
            ear_thresh = base * 0.10
            hand_thresh = base * 0.22
            shoulder_top_y = int(self.h * 0.45)

        # ---------------------------
        # 1) PHONE CALL
        # ---------------------------
        near_left_ear = le is not None and self._point_to_bbox_dist(le, phone_xyxy) < ear_thresh
        near_right_ear = re is not None and self._point_to_bbox_dist(re, phone_xyxy) < ear_thresh
        near_ear = near_left_ear or near_right_ear

        # Head region gate: prevents chest-held phone => "call"
        in_head_region = (phone_center[1] < shoulder_top_y) or (y1 < shoulder_top_y)

        if near_ear and in_head_region:
            if self._phone_state != "call" and self._cooldown("PHONE_CALL", 3.5):
                self._phone_state = "call"
                return "بتكلم في التليفون."
            self._phone_state = "call"
            return None

        # ---------------------------
        # 2/3) NOT A CALL -> typing/scrolling by hands
        # ---------------------------
        near_left_hand = left_hand is not None and self._point_to_bbox_dist(left_hand, phone_xyxy) < hand_thresh
        near_right_hand = right_hand is not None and self._point_to_bbox_dist(right_hand, phone_xyxy) < hand_thresh
        hands_near = (1 if near_left_hand else 0) + (1 if near_right_hand else 0)

        if hands_near >= 2:
            if self._phone_state != "typing" and self._cooldown("PHONE_TYPING", 2.5):
                self._phone_state = "typing"
                return "بتكتب على الموبايل."
            self._phone_state = "typing"
            return None

        if hands_near == 1:
            if self._phone_state != "scrolling" and self._cooldown("PHONE_SCROLLING", 2.5):
                self._phone_state = "scrolling"
                return "بتقلب في الموبايل."
            self._phone_state = "scrolling"
            return None

        self._phone_state = "none"
        return None
