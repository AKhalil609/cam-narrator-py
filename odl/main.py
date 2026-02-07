import cv2
from ultralytics import YOLO
import torch
import mediapipe as mp

from events import EventEngine, Det
from tts import TTS


PHONE_LABELS = {"cell phone", "mobile phone", "phone"}  # YOLO COCO uses "cell phone" typically


def main():
    cap = cv2.VideoCapture(0)  # 0 = default camera
    if not cap.isOpened():
        raise RuntimeError(
            "Could not open webcam. Try changing VideoCapture(0) to (1) or grant camera permissions."
        )

    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("Could not read from webcam.")
    h, w = frame.shape[:2]

    # Use Apple GPU if available, else CPU
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print("Using device:", device)

    # YOLO model
    model = YOLO("yolov8n.pt")  # downloads on first run

    # MediaPipe Pose (ears)
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    events = EventEngine(frame_w=w, frame_h=h)
    tts = TTS(cooldown_s=2.5)

    detect_every = 2  # run YOLO every N frames (increase if slow)
    frame_idx = 0
    last_text = ""

    # keep last detections so we can draw them even on skipped frames
    last_dets = []

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # --- MediaPipe Pose (ears) ---
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pose_result = pose.process(rgb)

        left_ear_xy = None
        right_ear_xy = None

        if pose_result.pose_landmarks:
            lm = pose_result.pose_landmarks.landmark
            # LEFT_EAR=7, RIGHT_EAR=8 in MediaPipe Pose
            le = lm[7]
            re = lm[8]

            if le.visibility > 0.5:
                left_ear_xy = (int(le.x * w), int(le.y * h))
            if re.visibility > 0.5:
                right_ear_xy = (int(re.x * w), int(re.y * h))

        # draw ear points for debugging
        if left_ear_xy:
            cv2.circle(frame, left_ear_xy, 6, (255, 0, 255), -1)
        if right_ear_xy:
            cv2.circle(frame, right_ear_xy, 6, (255, 0, 255), -1)

        # --- YOLO detection (every N frames) ---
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

            # 1) basic events (enter/drop)
            basic_text = events.update_basic_events(dets)
            if basic_text:
                last_text = basic_text
                print(basic_text)
                tts.say(basic_text)

            # 2) phone near ear event
            phone_dets = [d for d in dets if d.cls in PHONE_LABELS]
            phone_text = events.update_phone_near_ear(phone_dets, left_ear_xy, right_ear_xy)
            if phone_text:
                last_text = phone_text
                print(phone_text)
                tts.say(phone_text)

        # --- Draw detections (use last_dets) ---
        for d in last_dets:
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

        # Draw floor zone line
        cv2.line(frame, (0, events.floor_y), (w, events.floor_y), (255, 255, 0), 2)
        cv2.putText(
            frame,
            "FLOOR ZONE",
            (10, max(20, events.floor_y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2,
        )

        # Show last triggered text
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
