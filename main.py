import cv2
import torch
import time
from typing import Optional, Tuple, Dict, List

from config import AppConfig, PHONE_LABELS
from events import EventEngine, Det
from tts import TTS
from llm import LLM
from detectors import YoloDetector, PoseDetector
from drawing import draw_detections, draw_status_text, draw_pose_points

Point = Tuple[int, int]

class CamNarratorApp:
    def __init__(self, config: AppConfig):
        self.config = config
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        print(f"Initializing Cam Narrator on device: {self.device}")

        # Initialize Detectors
        self.yolo = YoloDetector(config.yolo_model)
        self.pose_detector = PoseDetector(
            model_complexity=config.mp_model_complexity,
            min_detection_confidence=config.mp_min_detection_conf,
            min_tracking_confidence=config.mp_min_tracking_conf,
            visibility_threshold=config.ear_visibility_threshold
        )

        # Initialize Engines
        self.tts = TTS(cooldown_s=config.tts_cooldown_s)
        self.llm = LLM(cooldown_s=config.tts_cooldown_s)
        
        self.cap: Optional[cv2.VideoCapture] = None
        self.events: Optional[EventEngine] = None
        
        self.last_text = ""
        self.last_dets: List[Det] = []
        self.frame_idx = 0

    def _handle_events(self, dets: List[Det], pose_pts: Dict[str, Optional[Point]]):
        """Processes detections and triggers LLM/TTS if an event occurs."""
        # 1. Basic Events (e.g. Entering room)
        basic_event = self.events.update_basic_events(dets)
        if basic_event:
            self._narrate(basic_event)

        # 2. Phone Activity
        phone_dets = [d for d in dets if d.cls in PHONE_LABELS]
        phone_event = self.events.update_phone_activity(phone_dets, pose_pts)
        if phone_event:
            self._narrate(phone_event)

    def _narrate(self, event_text: str):
        """Generates mom commentary and speaks it."""
        mom_text = self.llm.generate_disappointed_mom(event_text)
        final_text = mom_text or event_text
        print(f"EVENT: {event_text} -> MOM: {final_text}")
        self.last_text = final_text
        self.tts.say(final_text)

    def run(self):
        self.cap = cv2.VideoCapture(self.config.camera_index)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open webcam {self.config.camera_index}")

        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError("Could not read from webcam.")
        
        h, w = frame.shape[:2]
        self.events = EventEngine(frame_w=w, frame_h=h)

        print("Press 'q' to quit.")
        
        try:
            while True:
                ok, frame = self.cap.read()
                if not ok: break

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pose_pts = self.pose_detector.detect(rgb, w, h)

                # Detection Cycle
                if self.frame_idx % self.config.detect_every_n_frames == 0:
                    self.last_dets = self.yolo.detect(frame, conf=self.config.yolo_conf)
                    self._handle_events(self.last_dets, pose_pts)

                # Visualization
                draw_detections(frame, self.last_dets)
                draw_pose_points(frame, pose_pts)
                draw_status_text(frame, self.last_text)

                cv2.imshow("Cam Narrator", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

                self.frame_idx += 1
        finally:
            self.cap.release()
            cv2.destroyAllWindows()

if __name__ == "__main__":
    config = AppConfig()
    app = CamNarratorApp(config)
    app.run()