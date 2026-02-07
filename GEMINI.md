# Cam Narrator - GEMINI.md

## Project Overview
Cam Narrator is a real-time computer vision application designed to provide humorous, "disappointed Egyptian mom" style commentary on a user's activities. It monitors a camera feed to detect specific events—such as someone entering the room or a person being distracted by their phone—and responds with sassy, persona-consistent remarks in Egyptian Arabic.

The project combines state-of-the-art computer vision (YOLOv8, MediaPipe) with Large Language Models (LLM) and Text-to-Speech (TTS) to create an interactive and entertaining experience.

## Main Technologies
- **Computer Vision:** 
  - [YOLOv8](https://github.com/ultralytics/ultralytics) (via `ultralytics`) for real-time object detection (person, cell phone).
  - [MediaPipe Pose](https://google.github.io/mediapipe/solutions/pose.html) for fine-grained body part tracking (ears, wrists, shoulders).
- **LLM Integration:** OpenAI-compatible API client for generating sarcastic commentary.
- **Text-to-Speech:** [edge-tts](https://github.com/rany2/edge-tts) for high-quality Microsoft Edge neural voices (specifically `ar-EG-SalmaNeural`).
- **Processing:** Python with OpenCV for image processing and visualization.

## Project Structure
- `main.py`: The application entry point. Handles the camera loop, coordinates detection, event processing, and UI rendering.
- `config.py`: Contains `AppConfig` with adjustable thresholds for detection, timing, and model selection.
- `events.py`: The "brain" of the application. Detects complex behaviors like "phone calls" (phone near ear) or "scrolling" (hand near phone) and manages event debouncing.
- `llm.py`: Handles communication with the LLM provider. Includes guardrails to ensure responses are short, Arabic-only, and fit the "Egyptian mom" persona.
- `tts.py`: Manages audio synthesis and playback, with support for fallback engines (macOS `say`).
- `detectors.py`: Clean wrappers for YOLO and MediaPipe detection logic.
- `drawing.py`: Helper functions for OpenCV visualization (boxes, labels, status text).
- `yolov8n.pt`: Pre-trained YOLOv8 nano model weights.

## Building and Running

### Prerequisites
- Python 3.10+
- macOS (preferred for `afplay` and `say` support) or Linux/Windows with appropriate audio players.
- An OpenAI-compatible LLM server (e.g., [Ollama](https://ollama.com/), [LocalAI](https://localai.io/), or OpenAI API).

### Setup
1. **Install Dependencies:**
   ```bash
   pip install opencv-python ultralytics mediapipe edge-tts requests torch
   ```
2. **Configure LLM:**
   The app defaults to `http://localhost:11434/v1` (Ollama default). Set environment variables if using a different provider:
   - `LLM_BASE_URL`: API endpoint.
   - `LLM_API_KEY`: API key (if needed).
   - `LLM_MODEL`: Model name (e.g., `qwen2.5:3b`, `gpt-4o`).

### Execution
Run the main script:
```bash
python main.py
```
Press `q` in the camera window to quit.

## Development Conventions
- **Type Hinting:** All functions and classes should use Python type hints for better maintainability and IDE support.
- **Arabic Context:** Event descriptions in `events.py` are written in Arabic. This ensures the LLM receives the nuance of the event in the target language, resulting in higher quality Egyptian dialect responses.
- **Configuration over Hardcoding:** Use `config.py` for any tuning parameters (confidence thresholds, cooldowns, etc.).
- **Debouncing:** Always use the `EventEngine` cooldown logic to avoid spamming the user with repeated commentary for the same event.
