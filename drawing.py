from typing import List, Optional, Tuple, Dict
import cv2
from events import Det

Point = Tuple[int, int]

def draw_pose_points(frame, pose_pts: Dict[str, Optional[Point]], color=(255, 0, 255), radius: int = 6) -> None:
    """Draws tracked pose points on the frame."""
    for name, pt in pose_pts.items():
        if pt:
            cv2.circle(frame, pt, radius, color, -1)

def draw_detections(frame, dets: List[Det], color=(0, 255, 0)) -> None:
    """Draws YOLO detection boxes and labels."""
    for d in dets:
        x1, y1, x2, y2 = d.xyxy
        label = f"{d.cls} {d.conf:.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame,
            label,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
        )

def draw_status_text(frame, text: str, pos=(10, 30), color=(255, 255, 255)) -> None:
    """Draws the current event/narration text on the frame."""
    if not text:
        return
    # Simple shadow/outline for readability
    cv2.putText(frame, text, (pos[0]+1, pos[1]+1), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

def draw_floor_zone(frame, floor_y: int, frame_w: int, color=(255, 255, 0)) -> None:
    """Draws a line indicating the floor zone for event detection."""
    cv2.line(frame, (0, floor_y), (frame_w, floor_y), color, 2)
    cv2.putText(
        frame,
        "FLOOR ZONE",
        (10, max(20, floor_y - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2,
    )

def draw_ear_points(frame, left_ear: Optional[Point], right_ear: Optional[Point]) -> None:
    """Legacy helper for drawing only ears."""
    if left_ear:
        cv2.circle(frame, left_ear, 6, (255, 0, 255), -1)
    if right_ear:
        cv2.circle(frame, right_ear, 6, (255, 0, 255), -1)