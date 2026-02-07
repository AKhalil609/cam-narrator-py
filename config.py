from dataclasses import dataclass
from typing import FrozenSet


PHONE_LABELS: FrozenSet[str] = frozenset({"cell phone", "mobile phone", "phone"})


@dataclass(frozen=True)
class AppConfig:
    camera_index: int = 0

    # YOLO
    yolo_model: str = "yolov8n.pt"
    yolo_conf: float = 0.30
    detect_every_n_frames: int = 2

    # Person / floor logic
    person_conf: float = 0.40
    non_person_conf: float = 0.35
    floor_zone_top_ratio: float = 0.70  # bottom 30%

    # MediaPipe
    mp_model_complexity: int = 1
    mp_min_detection_conf: float = 0.5
    mp_min_tracking_conf: float = 0.5
    ear_visibility_threshold: float = 0.5

    # Phone near ear logic
    phone_near_ear_distance_ratio: float = 0.14
    phone_near_ear_required_streak: int = 6

    # Speaking
    tts_cooldown_s: float = 2.5
