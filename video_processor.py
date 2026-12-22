import cv2
import subprocess
import os


def crop_vertical_with_face_tracking(input_video: str, cropped_video: str):
    cap = cv2.VideoCapture(input_video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # 9:16 hedef kırpma genişliği
    crop_w = int(height * 9 / 16)
    if crop_w > width:
        crop_w = width
    crop_h = height

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(cropped_video, fourcc, fps, (1080, 1920))

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)

    smooth_center_x = width / 2.0
    alpha = 0.08  # Kamera yumuşatma katsayısı

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Performans için her 3 karede bir yüz tespiti yap
        if frame_idx % 3 == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
            if len(faces) > 0:
                # En büyük yüzü hedef al
                x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
                target_x = x + w / 2.0
                smooth_center_x = (1 - alpha) * smooth_center_x + alpha * target_x

        x1 = int(smooth_center_x - crop_w / 2.0)
        x1 = max(0, min(x1, width - crop_w))
        cropped = frame[0:crop_h, x1 : x1 + crop_w]
        resized = cv2.resize(cropped, (1080, 1920))
        out.write(resized)
        frame_idx += 1

    cap.release()
    out.release()


def merge_audio_and_burn_subtitles(
    cropped_video: str,
    original_video: str,
    ass_path: str,
    output_video: str,
):
    if not os.path.exists(ass_path) or os.path.getsize(ass_path) == 0:
        raise RuntimeError("subtitles.ass dosyası oluşturulamamış veya boş!")

    safe_ass = os.path.relpath(ass_path).replace("\\", "/")

    cmd = [
        "ffmpeg", "-y",
        "-i", cropped_video,
        "-i", original_video,
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-vf", f"ass={safe_ass}",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "23",
        "-c:a", "aac",
        "-b:a", "192k",
        "-ar", "44100",
        "-ac", "2",
        "-af", "aresample=async=1",
        "-shortest",
        output_video,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="ignore")
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg hatası:\n{res.stderr}")