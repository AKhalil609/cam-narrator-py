from __future__ import annotations

from typing import List, Optional, Tuple
import cv2
import mediapipe as mp
import torch
from ultralytics import YOLO

from events import Det


Point = Tuple[int, int]


class EarDetector:
    """MediaPipe Pose wrapper that returns ear pixel coordinates when visible."""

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

    def detect(self, frame_bgr, frame_w: int, frame_h: int) -> Tuple[Optional[Point], Optional[Point]]:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self.pose.process(rgb)

        left_ear = None
        right_ear = None

        if res.pose_landmarks:
            lm = res.pose_landmarks.landmark
            # LEFT_EAR=7, RIGHT_EAR=8
            le = lm[7]
            re = lm[8]

            if le.visibility > self.visibility_threshold:
                left_ear = (int(le.x * frame_w), int(le.y * frame_h))
            if re.visibility > self.visibility_threshold:
                right_ear = (int(re.x * frame_w), int(re.y * frame_h))

        return left_ear, right_ear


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
