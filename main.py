import sys
import os
import subprocess
import traceback
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QLineEdit, QPushButton, QComboBox, QProgressBar,
    QTextEdit, QMessageBox, QFrame, QRadioButton, QButtonGroup, QFileDialog
)
from PyQt5.QtCore import QThread, pyqtSignal, Qt
from PyQt5.QtGui import QFont

from heatmap_finder import get_most_replayed_range
from transcriber import generate_ass_subtitles
from video_processor import crop_vertical_with_face_tracking, merge_audio_and_burn_subtitles


STYLESHEET = """
QMainWindow, QWidget#centralWidget {
    background-color: #F7F4F8;
    color: #1F2430;
    font-family: 'Segoe UI', Arial, sans-serif;
}
QLabel#appTitle { font-size: 24px; font-weight: 800; color: #1B1E28; }
QLabel#appSubtitle { font-size: 13px; color: #5C6274; }
QFrame#card { background-color: #FFFFFF; border: 1px solid #E6DFE9; border-radius: 16px; }
QLabel#sectionTitle { font-size: 12px; font-weight: 800; color: #D93B72; letter-spacing: 0.6px; }
QLabel#fieldLabel { color: #363C4A; font-size: 13px; font-weight: 600; }
QRadioButton { color: #2B303D; font-size: 13.5px; font-weight: 600; spacing: 8px; }
QRadioButton::indicator { width: 18px; height: 18px; }
QLineEdit, QComboBox {
    background-color: #FAF8FB; color: #1A1D26; border: 1.5px solid #D9D1DF;
    border-radius: 10px; padding: 0px 12px; font-size: 14px; font-weight: 500;
}
QLineEdit:focus, QComboBox:focus { background-color: #FFFFFF; border: 1.5px solid #E84A7F; }
QComboBox::drop-down {
    subcontrol-origin: padding; subcontrol-position: top right; width: 34px;
    border-left: 1px solid #E3DCE8; border-top-right-radius: 10px;
    border-bottom-right-radius: 10px; background-color: #F3EEF6;
}
QComboBox::down-arrow {
    width: 0px; height: 0px; border-left: 5px solid transparent;
    border-right: 5px solid transparent; border-top: 6px solid #6E657A;
}
QComboBox QAbstractItemView {
    background-color: #FFFFFF; color: #1A1D26; border: 1px solid #D9D1DF;
    border-radius: 8px; padding: 4px; font-size: 14px;
    selection-background-color: #FCE4EE; selection-color: #B8255A; outline: 0;
}
QPushButton#primaryBtn {
    background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #E84A7F, stop:1 #F4729C);
    color: #FFFFFF; border: none; border-radius: 12px; font-size: 15px; font-weight: 700; padding: 0px 20px;
}
QPushButton#primaryBtn:disabled { background-color: #D8D2DC; color: #7D7887; }
QPushButton#secondaryBtn {
    background-color: #FFFFFF; color: #2B303D; border: 1.5px solid #D9D1DF;
    border-radius: 12px; font-size: 14px; font-weight: 600; padding: 0px 16px;
}
QPushButton#secondaryBtn:hover {
    background-color: #FFF2F7; border-color: #E84A7F; color: #B8255A;
}
QLabel#statusBadge {
    background-color: #F2ECF5; color: #5C4B66; border-radius: 8px;
    padding: 3px 10px; font-size: 12px; font-weight: 600;
}
QProgressBar {
    background-color: #EFEAF2; border: 1px solid #E1D9E6; border-radius: 10px;
    min-height: 22px; max-height: 22px; text-align: center; color: #1F2430; font-size: 12px; font-weight: 700;
}
QProgressBar::chunk {
    background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #E84A7F, stop:1 #F4729C);
    border-radius: 9px;
}
QTextEdit#logBox {
    background-color: #FAF8FB; color: #2B303D; border: 1px solid #E3DCE8;
    border-radius: 10px; padding: 10px; font-family: 'Consolas', 'Courier New', monospace; font-size: 12.5px;
}
"""


class ShortsWorker(QThread):
    log_signal = pyqtSignal(str)
    progress_signal = pyqtSignal(int)
    finished_signal = pyqtSignal(str)
    error_signal = pyqtSignal(str)

    def __init__(
        self,
        url,
        model_size,
        language,
        mode,
        clip_duration,
        start_sec,
        end_sec,
        custom_terms="",
        cookies_path="",
    ):
        super().__init__()
        self.url = url
        self.model_size = model_size
        self.language = language
        self.mode = mode
        self.clip_duration = clip_duration
        self.start_sec = start_sec.strip()
        self.end_sec = end_sec.strip()
        self.custom_terms = custom_terms.strip()
        self.cookies_path = cookies_path.strip()

    def run(self):
        try:
            os.makedirs("temp", exist_ok=True)
            os.makedirs("outputs", exist_ok=True)

            raw_video = os.path.join("temp", "raw_video.mp4")
            cropped_video = os.path.join("temp", "cropped_9_16.mp4")
            ass_path = os.path.join("temp", "subtitles.ass")
            output_video = os.path.join("outputs", "final_short.mp4")

            for path in (raw_video, cropped_video, ass_path):
                if os.path.exists(path):
                    os.remove(path)

            if self.mode == "auto":
                self.log_signal.emit(f"[0/4] En çok izlenen {self.clip_duration} sn aranıyor...")
                auto_start, auto_end, found = get_most_replayed_range(self.url, clip_duration=self.clip_duration)
                if found:
                    self.start_sec, self.end_sec = auto_start, auto_end
                else:
                    mins, secs = divmod(self.clip_duration, 60)
                    self.start_sec, self.end_sec = "00:00", f"{mins:02d}:{secs:02d}"
            else:
                self.log_signal.emit(f"[0/4] Manuel aralık: {self.start_sec} - {self.end_sec}")
            self.progress_signal.emit(10)

            self.log_signal.emit(f"[1/4] Kesit indiriliyor ({self.start_sec} - {self.end_sec})...")
            cmd = [
                "yt-dlp",
                "--js-runtimes", "deno",
                "-N", "4",
                "--continue",
                "--retries", "10",
                "--sleep-requests", "1",
                "--download-sections", f"*{self.start_sec}-{self.end_sec}",
                "--force-keyframes-at-cuts",
                "-f", "bestvideo[vcodec^=avc1][height<=1080]+bestaudio[ext=m4a]/best[ext=mp4]/best",
                "--merge-output-format", "mp4",
                "-o", raw_video,
            ]

            cookie_file = self.cookies_path
            if not cookie_file and os.path.exists("cookies.txt"):
                cookie_file = os.path.abspath("cookies.txt")

            if cookie_file and os.path.exists(cookie_file):
                self.log_signal.emit(f"      Cookie kullanılıyor: {os.path.basename(cookie_file)}")
                cmd.extend(["--cookies", cookie_file])

            cmd.append(self.url)

            result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="ignore")
            if result.returncode != 0 or not os.path.exists(raw_video):
                raise RuntimeError(result.stderr or result.stdout or "raw_video.mp4 oluşmadı.")
            self.progress_signal.emit(35)

            self.log_signal.emit(f"[2/4] Altyazı çıkarılıyor ({self.model_size}, {self.language})...")
            generate_ass_subtitles(raw_video, ass_path, self.model_size, self.language, initial_prompt=self.custom_terms)
            self.progress_signal.emit(60)

            self.log_signal.emit("[3/4] 9:16 yüz takibi ile kırpılıyor...")
            crop_vertical_with_face_tracking(raw_video, cropped_video)
            self.progress_signal.emit(82)

            self.log_signal.emit("[4/4] Ses + altyazı gömülüyor...")
            merge_audio_and_burn_subtitles(cropped_video, raw_video, ass_path, output_video)
            if not os.path.exists(output_video):
                raise RuntimeError("outputs/final_short.mp4 oluşturulamadı.")
            self.progress_signal.emit(100)

            self.log_signal.emit("✓ Tamamlandı!")
            self.finished_signal.emit(os.path.abspath(output_video))

        except BaseException:
            self.error_signal.emit(traceback.format_exc())


class ShortsApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("YouTube Shorts Otomasyon")
        self.resize(740, 900)
        self.setMinimumSize(680, 840)
        self.worker = None
        self.init_ui()

    def _make_card(self):
        card = QFrame()
        card.setObjectName("card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)
        return card, layout

    def _field_label(self, text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setObjectName("fieldLabel")
        return lbl

    def init_ui(self):
        central = QWidget()
        central.setObjectName("centralWidget")
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(24, 20, 24, 20)
        main_layout.setSpacing(16)

        title = QLabel("YouTube Shorts Üretici")
        title.setObjectName("appTitle")
        subtitle = QLabel("Otomatik en çok izlenen kesit, yüz takibi (9:16) ve çok dilli altyazı")
        subtitle.setObjectName("appSubtitle")
        main_layout.addWidget(title)
        main_layout.addWidget(subtitle)

        video_card, video_layout = self._make_card()
        sec1 = QLabel("VİDEO KAYNAĞI VE KESİT MODU")
        sec1.setObjectName("sectionTitle")
        video_layout.addWidget(sec1)

        video_layout.addWidget(self._field_label("YouTube Video Linki"))
        self.url_input = QLineEdit()
        self.url_input.setFixedHeight(44)
        self.url_input.setPlaceholderText("https://www.youtube.com/watch?v=...")
        video_layout.addWidget(self.url_input)

        cookie_row = QHBoxLayout()
        cookie_row.setSpacing(10)
        self.cookie_input = QLineEdit()
        self.cookie_input.setFixedHeight(40)
        default_cookie = os.path.abspath("cookies.txt")
        if os.path.exists(default_cookie):
            self.cookie_input.setText(default_cookie)
        self.cookie_input.setPlaceholderText("cookies.txt (opsiyonel - bot doğrulaması çıkarsa)")
        cookie_btn = QPushButton("Cookie Seç")
        cookie_btn.setObjectName("secondaryBtn")
        cookie_btn.setCursor(Qt.PointingHandCursor)
        cookie_btn.setFixedHeight(40)
        cookie_btn.clicked.connect(self.choose_cookie_file)
        cookie_row.addWidget(self.cookie_input)
        cookie_row.addWidget(cookie_btn)
        video_layout.addLayout(cookie_row)

        mode_row = QHBoxLayout()
        self.auto_radio = QRadioButton("Otomatik (En çok izlenen kısım)")
        self.manual_radio = QRadioButton("Manuel (Kendim seçeceğim)")
        self.auto_radio.setChecked(True)
        self.mode_group = QButtonGroup(self)
        self.mode_group.addButton(self.auto_radio)
        self.mode_group.addButton(self.manual_radio)
        self.auto_radio.toggled.connect(self._toggle_mode_ui)
        mode_row.addWidget(self.auto_radio)
        mode_row.addWidget(self.manual_radio)
        mode_row.addStretch()
        video_layout.addLayout(mode_row)

        self.auto_widget = QWidget()
        self.auto_widget.setFixedHeight(74)
        auto_layout = QVBoxLayout(self.auto_widget)
        auto_layout.setContentsMargins(0, 4, 0, 0)
        auto_layout.addWidget(self._field_label("Video Süresi"))
        self.duration_combo = QComboBox()
        self.duration_combo.setFixedHeight(44)
        for label, val in [("30 saniye", 30), ("45 saniye", 45), ("60 saniye (1 dk)", 60), ("90 saniye (1.5 dk)", 90)]:
            self.duration_combo.addItem(label, val)
        self.duration_combo.setCurrentIndex(1)
        auto_layout.addWidget(self.duration_combo)
        video_layout.addWidget(self.auto_widget)

        self.manual_widget = QWidget()
        self.manual_widget.setFixedHeight(74)
        manual_layout = QHBoxLayout(self.manual_widget)
        manual_layout.setContentsMargins(0, 4, 0, 0)
        start_col = QVBoxLayout()
        start_col.addWidget(self._field_label("Başlangıç (dk:sn)"))
        self.start_input = QLineEdit("00:00")
        self.start_input.setFixedHeight(44)
        start_col.addWidget(self.start_input)
        end_col = QVBoxLayout()
        end_col.addWidget(self._field_label("Bitiş (dk:sn)"))
        self.end_input = QLineEdit("00:45")
        self.end_input.setFixedHeight(44)
        end_col.addWidget(self.end_input)
        manual_layout.addLayout(start_col)
        manual_layout.addLayout(end_col)
        self.manual_widget.setVisible(False)
        video_layout.addWidget(self.manual_widget)
        main_layout.addWidget(video_card)

        sub_card, sub_layout = self._make_card()
        sec2 = QLabel("ALTYAZI VE MODEL AYARLARI")
        sec2.setObjectName("sectionTitle")
        sub_layout.addWidget(sec2)

        combo_row = QHBoxLayout()
        lang_col = QVBoxLayout()
        lang_col.addWidget(self._field_label("Dil"))
        self.lang_combo = QComboBox()
        self.lang_combo.setFixedHeight(44)
        self.lang_combo.addItems(["tr", "en", "auto"])
        lang_col.addWidget(self.lang_combo)

        model_col = QVBoxLayout()
        model_col.addWidget(self._field_label("Whisper Modeli"))
        self.model_combo = QComboBox()
        self.model_combo.setFixedHeight(44)
        self.model_combo.addItems(["small", "medium", "large-v3-turbo", "base"])
        model_col.addWidget(self.model_combo)
        combo_row.addLayout(lang_col)
        combo_row.addLayout(model_col)
        sub_layout.addLayout(combo_row)

        sub_layout.addWidget(self._field_label("Özel Terimler / Yabancı Kelimeler (virgülle, opsiyonel)"))
        self.terms_input = QLineEdit()
        self.terms_input.setFixedHeight(44)
        self.terms_input.setPlaceholderText("Örn: API, Flutter, GitHub, Valorant, commit")
        sub_layout.addWidget(self.terms_input)
        main_layout.addWidget(sub_card)

        btn_row = QHBoxLayout()
        self.start_btn = QPushButton("Shorts Üret")
        self.start_btn.setObjectName("primaryBtn")
        self.start_btn.setCursor(Qt.PointingHandCursor)
        self.start_btn.setFixedHeight(48)
        self.start_btn.clicked.connect(self.start_pipeline)

        self.open_folder_btn = QPushButton("Klasörü Aç")
        self.open_folder_btn.setObjectName("secondaryBtn")
        self.open_folder_btn.setCursor(Qt.PointingHandCursor)
        self.open_folder_btn.setFixedHeight(48)
        self.open_folder_btn.clicked.connect(self.open_output_folder)

        btn_row.addWidget(self.start_btn, 3)
        btn_row.addWidget(self.open_folder_btn, 1)
        main_layout.addLayout(btn_row)

        log_card, log_layout = self._make_card()
        log_header = QHBoxLayout()
        sec3 = QLabel("İŞLEM DURUMU")
        sec3.setObjectName("sectionTitle")
        self.status_label = QLabel("Hazır")
        self.status_label.setObjectName("statusBadge")
        log_header.addWidget(sec3)
        log_header.addStretch()
        log_header.addWidget(self.status_label)
        log_layout.addLayout(log_header)

        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        log_layout.addWidget(self.progress_bar)

        self.log_box = QTextEdit()
        self.log_box.setObjectName("logBox")
        self.log_box.setReadOnly(True)
        self.log_box.setMinimumHeight(120)
        log_layout.addWidget(self.log_box)
        main_layout.addWidget(log_card, 1)

    def choose_cookie_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "YouTube Cookie Dosyası Seç",
            os.getcwd(),
            "Text Files (*.txt);;All Files (*.*)",
        )
        if path:
            self.cookie_input.setText(path)

    def _toggle_mode_ui(self):
        is_auto = self.auto_radio.isChecked()
        self.auto_widget.setVisible(is_auto)
        self.manual_widget.setVisible(not is_auto)

    def _set_status(self, text: str, bg: str, fg: str):
        self.status_label.setText(text)
        self.status_label.setStyleSheet(
            f"background-color: {bg}; color: {fg}; border-radius: 8px; padding: 3px 10px; font-size: 12px; font-weight: 600;"
        )

    def open_output_folder(self):
        out_dir = os.path.abspath("outputs")
        os.makedirs(out_dir, exist_ok=True)
        os.startfile(out_dir)

    def start_pipeline(self):
        url = self.url_input.text().strip()
        if not url:
            QMessageBox.warning(self, "Eksik Bilgi", "Lütfen bir YouTube linki girin.")
            return
        mode = "auto" if self.auto_radio.isChecked() else "manual"
        self.start_btn.setEnabled(False)
        self._set_status("Çalışıyor...", "#FCE4EE", "#B8255A")
        self.progress_bar.setValue(0)
        self.log_box.clear()

        self.worker = ShortsWorker(
            url=url,
            model_size=self.model_combo.currentText(),
            language=self.lang_combo.currentText(),
            mode=mode,
            clip_duration=self.duration_combo.currentData(),
            start_sec=self.start_input.text(),
            end_sec=self.end_input.text(),
            custom_terms=self.terms_input.text(),
            cookies_path=self.cookie_input.text(),
        )
        self.worker.log_signal.connect(self.log_box.append)
        self.worker.progress_signal.connect(self.progress_bar.setValue)
        self.worker.finished_signal.connect(self.on_finished)
        self.worker.error_signal.connect(self.on_error)
        self.worker.start()

    def on_finished(self, path: str):
        self.start_btn.setEnabled(True)
        self._set_status("Tamamlandı", "#E6F6EC", "#1B7A43")
        QMessageBox.information(self, "Başarılı", f"Shorts hazır!\n{path}")

    def on_error(self, msg: str):
        self.start_btn.setEnabled(True)
        self._set_status("Hata oluştu", "#FDE8E8", "#B42318")
        self.log_box.append(f"HATA:\n{msg}")
        QMessageBox.critical(self, "Hata Oluştu", msg.splitlines()[-1] if msg else "Bilinmeyen hata")

    def closeEvent(self, event):
        if self.worker and self.worker.isRunning():
            reply = QMessageBox.question(
                self,
                "İşlem Devam Ediyor",
                "Video işleniyor. Pencereyi kapatmak istiyor musun?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply == QMessageBox.No:
                event.ignore()
                return
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setFont(QFont("Segoe UI", 10))
    app.setStyleSheet(STYLESHEET)
    win = ShortsApp()
    win.show()
    sys.exit(app.exec_())