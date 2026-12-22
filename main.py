import sys
import os
import subprocess
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QLineEdit, QPushButton, QComboBox, QProgressBar, QTextEdit, QMessageBox
)
from PyQt5.QtCore import QThread, pyqtSignal

from heatmap_finder import get_most_replayed_range
from transcriber import generate_ass_subtitles
from video_processor import crop_vertical_with_face_tracking, merge_audio_and_burn_subtitles


class ShortsWorker(QThread):
    log_signal = pyqtSignal(str)
    progress_signal = pyqtSignal(int)
    finished_signal = pyqtSignal(str)
    error_signal = pyqtSignal(str)

    def __init__(self, url: str, model_size: str, language: str, start_sec: str, end_sec: str):
        super().__init__()
        self.url = url
        self.model_size = model_size
        self.language = language
        self.start_sec = start_sec.strip()
        self.end_sec = end_sec.strip()

    def run(self):
        try:
            os.makedirs("temp", exist_ok=True)
            os.makedirs("outputs", exist_ok=True)

            full_video = os.path.join("temp", "full_video.mp4")
            raw_video = os.path.join("temp", "raw_video.mp4")
            cropped_video = os.path.join("temp", "cropped_9_16.mp4")
            ass_path = os.path.join("temp", "subtitles.ass")
            output_video = os.path.join("outputs", "final_short.mp4")

            # Eski geçici dosyaları temizle
            for path in (full_video, raw_video, cropped_video, ass_path):
                if os.path.exists(path):
                    os.remove(path)

            # 0. En çok izlenen (Most Replayed) bölümü otomatik bul
            self.log_signal.emit("0/4 En çok izlenen bölüm aranıyor (YouTube heatmap)...")
            auto_start, auto_end, found = get_most_replayed_range(self.url, clip_duration=45)
            if found:
                self.start_sec, self.end_sec = auto_start, auto_end
                self.log_signal.emit(f"En çok izlenen aralık bulundu: {self.start_sec} - {self.end_sec}")
            else:
                self.log_signal.emit("Bu videoda ısı haritası yok; girdiğin aralık kullanılıyor.")
            self.progress_signal.emit(10)

            # 1. yt-dlp ile tam videoyu indir (Deno ile imza çözme)
            self.log_signal.emit("1/4 Video indiriliyor (yt-dlp + Deno)...")
            cmd = [
                "yt-dlp",
                "--js-runtimes", "deno",
                "--continue",
                "--retries", "10",
                "-f", "bestvideo[vcodec^=avc1][height<=1080]+bestaudio[ext=m4a]/best[ext=mp4]/best",
                "--merge-output-format", "mp4",
                "-o", full_video,
                self.url,
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="ignore")
            if result.returncode != 0:
                raise RuntimeError(result.stderr or result.stdout)
            self.progress_signal.emit(25)

            # 1.5 Seçilen aralığı yerel FFmpeg ile kes
            if self.start_sec and self.end_sec:
                self.log_signal.emit(f"1.5/4 Kesit alınıyor ({self.start_sec} - {self.end_sec})...")
                cut_cmd = [
                    "ffmpeg", "-y",
                    "-ss", self.start_sec,
                    "-to", self.end_sec,
                    "-i", full_video,
                    "-c:v", "libx264", "-preset", "fast",
                    "-c:a", "aac", "-b:a", "192k",
                    raw_video,
                ]
                cut_res = subprocess.run(cut_cmd, capture_output=True, text=True, encoding="utf-8", errors="ignore")
                if cut_res.returncode != 0:
                    raise RuntimeError(cut_res.stderr or cut_res.stdout)
            else:
                os.replace(full_video, raw_video)
            self.progress_signal.emit(35)

            # 2. faster-whisper ile altyazı üretme
            self.log_signal.emit(f"2/4 Altyazı çıkarılıyor ({self.model_size}, {self.language})...")
            generate_ass_subtitles(raw_video, ass_path, self.model_size, self.language)
            self.progress_signal.emit(60)

            # 3. OpenCV Haar Cascade ile 9:16 dikey kırpma
            self.log_signal.emit("3/4 Yüz takip edilip 9:16 dikey kırpılıyor...")
            crop_vertical_with_face_tracking(raw_video, cropped_video)
            self.progress_signal.emit(82)

            # 4. FFmpeg ile ses + altyazı birleştirme
            self.log_signal.emit("4/4 Altyazılar gömülüyor ve ses birleştiriliyor (FFmpeg)...")
            merge_audio_and_burn_subtitles(cropped_video, raw_video, ass_path, output_video)
            self.progress_signal.emit(100)

            self.log_signal.emit("Tamamlandı!")
            self.finished_signal.emit(os.path.abspath(output_video))

        except Exception as e:
            self.error_signal.emit(str(e))


class ShortsApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Otomatik YouTube Shorts Üretici")
        self.resize(580, 460)
        self.worker = None
        self.init_ui()

    def init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout()

        layout.addWidget(QLabel("YouTube Video Linki:"))
        self.url_input = QLineEdit()
        self.url_input.setPlaceholderText("https://www.youtube.com/watch?v=...")
        layout.addWidget(self.url_input)

        # Süre Aralığı (Isı haritası yoksa yedek olarak kullanılır)
        time_layout = QHBoxLayout()
        time_layout.addWidget(QLabel("Başlangıç (yedek):"))
        self.start_input = QLineEdit("00:00")
        time_layout.addWidget(self.start_input)

        time_layout.addWidget(QLabel("Bitiş (yedek):"))
        self.end_input = QLineEdit("00:45")
        time_layout.addWidget(self.end_input)
        layout.addLayout(time_layout)

        # Dil ve Model Ayarları
        settings_layout = QHBoxLayout()
        settings_layout.addWidget(QLabel("Dil:"))
        self.lang_combo = QComboBox()
        self.lang_combo.addItems(["en", "tr", "auto"])
        settings_layout.addWidget(self.lang_combo)

        settings_layout.addWidget(QLabel("Whisper Modeli:"))
        self.model_combo = QComboBox()
        self.model_combo.addItems(["small", "base", "medium"])
        settings_layout.addWidget(self.model_combo)
        layout.addLayout(settings_layout)

        self.start_btn = QPushButton("Shorts Üret")
        self.start_btn.setFixedHeight(40)
        self.start_btn.clicked.connect(self.start_pipeline)
        layout.addWidget(self.start_btn)

        self.progress_bar = QProgressBar()
        layout.addWidget(self.progress_bar)

        layout.addWidget(QLabel("İşlem Günlüğü:"))
        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        layout.addWidget(self.log_box)

        central.setLayout(layout)

    def start_pipeline(self):
        url = self.url_input.text().strip()
        if not url:
            QMessageBox.warning(self, "Eksik Bilgi", "Lütfen bir YouTube linki girin.")
            return

        self.start_btn.setEnabled(False)
        self.progress_bar.setValue(0)
        self.log_box.clear()

        self.worker = ShortsWorker(
            url=url,
            model_size=self.model_combo.currentText(),
            language=self.lang_combo.currentText(),
            start_sec=self.start_input.text(),
            end_sec=self.end_input.text(),
        )
        self.worker.log_signal.connect(self.log_box.append)
        self.worker.progress_signal.connect(self.progress_bar.setValue)
        self.worker.finished_signal.connect(self.on_finished)
        self.worker.error_signal.connect(self.on_error)
        self.worker.start()

    def on_finished(self, path: str):
        self.start_btn.setEnabled(True)
        QMessageBox.information(self, "Başarılı", f"Shorts hazır!\n{path}")

    def on_error(self, msg: str):
        self.start_btn.setEnabled(True)
        self.log_box.append(f"HATA: {msg}")
        QMessageBox.critical(self, "Hata Oluştu", msg)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = ShortsApp()
    win.show()
    sys.exit(app.exec_())