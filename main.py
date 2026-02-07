import cv2
from ultralytics import YOLO
import torch
import mediapipe as mp
from llm import LLM
from typing import Optional, Tuple, Dict

from events import EventEngine, Det
from tts import TTS


PHONE_LABELS = {"cell phone", "mobile phone", "phone"}
Point = Tuple[int, int]


def _get_pose_points(
    pose_result,
    frame_w: int,
    frame_h: int,
    visibility_threshold: float = 0.5,
) -> Dict[str, Optional[Point]]:
    """
    Extract pose points used by our rules.
    We use wrists AND index-finger points as fallback because wrists are often missing.
    """
    pts: Dict[str, Optional[Point]] = {
        "left_ear": None,
        "right_ear": None,
        "left_shoulder": None,
        "right_shoulder": None,
        "left_wrist": None,
        "right_wrist": None,
        "left_index": None,
        "right_index": None,
    }

    if not pose_result.pose_landmarks:
        return pts

    lm = pose_result.pose_landmarks.landmark

    def get_pt(idx: int) -> Optional[Point]:
        p = lm[idx]
        if p.visibility > visibility_threshold:
            return (int(p.x * frame_w), int(p.y * frame_h))
        return None

    # MediaPipe Pose indices
    # ears: 7,8 | shoulders: 11,12 | wrists: 15,16 | index: 19,20
    pts["left_ear"] = get_pt(7)
    pts["right_ear"] = get_pt(8)
    pts["left_shoulder"] = get_pt(11)
    pts["right_shoulder"] = get_pt(12)
    pts["left_wrist"] = get_pt(15)
    pts["right_wrist"] = get_pt(16)
    pts["left_index"] = get_pt(19)
    pts["right_index"] = get_pt(20)

    return pts


def _draw_point(frame, pt: Optional[Point], color, r: int = 6) -> None:
    if pt is None:
        return
    cv2.circle(frame, pt, r, color, -1)


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Try VideoCapture(1) or grant camera permissions.")

    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("Could not read from webcam.")
    h, w = frame.shape[:2]

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print("Using device:", device)

    model = YOLO("yolov8n.pt")

    from mediapipe.python.solutions import pose as mp_pose
    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    events = EventEngine(frame_w=w, frame_h=h)
    tts = TTS(cooldown_s=2.5)
    llm = LLM(cooldown_s=2.5)

    detect_every = 2
    frame_idx = 0
    last_text = ""
    last_dets = []

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # --- Pose points ---
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pose_result = pose.process(rgb)
        pose_pts = _get_pose_points(pose_result, frame_w=w, frame_h=h, visibility_threshold=0.5)

        # Debug draw
        _draw_point(frame, pose_pts["left_ear"], (255, 0, 255))
        _draw_point(frame, pose_pts["right_ear"], (255, 0, 255))
        _draw_point(frame, pose_pts["left_wrist"], (0, 255, 255))
        _draw_point(frame, pose_pts["right_wrist"], (0, 255, 255))
        _draw_point(frame, pose_pts["left_index"], (0, 200, 255))
        _draw_point(frame, pose_pts["right_index"], (0, 200, 255))
        _draw_point(frame, pose_pts["left_shoulder"], (255, 255, 0))
        _draw_point(frame, pose_pts["right_shoulder"], (255, 255, 0))

        # --- YOLO detection ---
        if frame_idx % detect_every == 0:
            results = model.predict(frame, device=device, conf=0.30, verbose=False)
            r = results[0]
            names = r.names

            dets = []
            if r.boxes is not None:
                for b in r.boxes:
                    cls_id = int(b.cls[0])
                    cls_name = names.get(cls_id, str(cls_id))
                    conf = float(b.conf[0])
                    x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
                    dets.append(Det(cls=cls_name, conf=conf, xyxy=(x1, y1, x2, y2)))

            last_dets = dets

            # ENTER_ROOM only
            basic_text = events.update_basic_events(dets)
            if basic_text:
                mom = llm.generate_disappointed_mom(basic_text)
                last_text = mom or basic_text
                print("EVENT:", basic_text)
                print("MOM:", last_text)
                tts.say(last_text)

            phone_dets = [d for d in dets if d.cls in PHONE_LABELS]
            phone_text = events.update_phone_activity(phone_dets, pose_pts)
            if phone_text:
                mom = llm.generate_disappointed_mom(phone_text)
                last_text = mom or phone_text
                print("EVENT:", phone_text)
                print("MOM:", last_text)
                tts.say(last_text)

        # Draw boxes
        for d in last_dets:
            x1, y1, x2, y2 = d.xyxy
            label = f"{d.cls} {d.conf:.2f}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # On-screen last message
        if last_text:
            cv2.putText(frame, last_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

        cv2.imshow("Cam Narrator (press q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
