from typing import List, Optional, Tuple
import cv2
from events import Det


Point = Tuple[int, int]


def draw_ear_points(frame, left_ear: Optional[Point], right_ear: Optional[Point]) -> None:
    if left_ear:
        cv2.circle(frame, left_ear, 6, (255, 0, 255), -1)
    if right_ear:
        cv2.circle(frame, right_ear, 6, (255, 0, 255), -1)


def draw_detections(frame, dets: List[Det]) -> None:
    for d in dets:
        x1, y1, x2, y2 = d.xyxy
        label = f"{d.cls} {d.conf:.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            frame,
            label,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )


def draw_floor_zone(frame, floor_y: int, frame_w: int) -> None:
    cv2.line(frame, (0, floor_y), (frame_w, floor_y), (255, 255, 0), 2)
    cv2.putText(
        frame,
        "FLOOR ZONE",
        (10, max(20, floor_y - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 0),
        2,
    )


def draw_status_text(frame, text: str) -> None:
    if not text:
        return
    cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
