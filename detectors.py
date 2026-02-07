from __future__ import annotations

from typing import List, Optional, Tuple
import cv2
import mediapipe as mp
import torch
from ultralytics import YOLO

from events import Det


Point = Tuple[int, int]


class PoseDetector:
    """MediaPipe Pose wrapper that returns all required landmarks for the event engine."""

    def __init__(
        self,
        *,
        model_complexity: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        visibility_threshold: float = 0.5,
    ):
        self.visibility_threshold = visibility_threshold
        from mediapipe.python.solutions import pose as mp_pose
        self.pose = mp_pose.Pose(
            static_image_mode=False,
            model_complexity=model_complexity,
            enable_segmentation=False,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def detect(self, frame_rgb, frame_w: int, frame_h: int) -> Dict[str, Optional[Point]]:
        res = self.pose.process(frame_rgb)
        pts: Dict[str, Optional[Point]] = {
            "left_ear": None, "right_ear": None,
            "left_shoulder": None, "right_shoulder": None,
            "left_wrist": None, "right_wrist": None,
            "left_index": None, "right_index": None,
        }

        if not res.pose_landmarks:
            return pts

        lm = res.pose_landmarks.landmark
        def get_pt(idx: int) -> Optional[Point]:
            p = lm[idx]
            if p.visibility > self.visibility_threshold:
                return (int(p.x * frame_w), int(p.y * frame_h))
            return None

        # MediaPipe indices: ears: 7,8 | shoulders: 11,12 | wrists: 15,16 | index: 19,20
        pts["left_ear"] = get_pt(7)
        pts["right_ear"] = get_pt(8)
        pts["left_shoulder"] = get_pt(11)
        pts["right_shoulder"] = get_pt(12)
        pts["left_wrist"] = get_pt(15)
        pts["right_wrist"] = get_pt(16)
        pts["left_index"] = get_pt(19)
        pts["right_index"] = get_pt(20)
        return pts


class EarDetector:
    """Legacy wrapper for backward compatibility or simple ear detection."""
    def __init__(self, **kwargs):
        self.detector = PoseDetector(**kwargs)

    def detect(self, frame_bgr, frame_w: int, frame_h: int) -> Tuple[Optional[Point], Optional[Point]]:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pts = self.detector.detect(rgb, frame_w, frame_h)
        return pts["left_ear"], pts["right_ear"]


class YoloDetector:
    """YOLO wrapper that returns typed detections."""

    def __init__(self, model_path: str):
        self.model = YOLO(model_path)
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"

    def detect(self, frame_bgr, conf: float) -> List[Det]:
        results = self.model.predict(frame_bgr, device=self.device, conf=conf, verbose=False)
        r = results[0]
        names = r.names

        dets: List[Det] = []
        if r.boxes is None:
            return dets

        for b in r.boxes:
            cls_id = int(b.cls[0])
            cls_name = names.get(cls_id, str(cls_id))
            score = float(b.conf[0])
            x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
            dets.append(Det(cls=cls_name, conf=score, xyxy=(x1, y1, x2, y2)))

        return dets
