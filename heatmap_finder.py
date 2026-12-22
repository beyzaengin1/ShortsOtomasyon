import json
import subprocess


def format_mm_ss(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    m, s = divmod(seconds, 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def get_most_replayed_range(url: str, clip_duration: int = 45):
    """YouTube'un heatmap (En Çok Tekrar Oynatılan) verisinden zirve anı bulur."""
    cmd = ["yt-dlp", "-J", "--no-download", url]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="ignore")
    if res.returncode != 0:
        raise RuntimeError(f"Video bilgisi alınamadı:\n{res.stderr}")

    info = json.loads(res.stdout)
    duration = float(info.get("duration") or 0)
    heatmap = info.get("heatmap")

    if not heatmap:
        # Yeni veya az izlenen videolarda YouTube ısı haritası verisi vermez
        return None, None, False

    peak = max(heatmap, key=lambda x: x.get("value", 0))
    peak_center = (float(peak["start_time"]) + float(peak["end_time"])) / 2.0

    start = max(0.0, peak_center - clip_duration / 2.0)
    end = start + clip_duration
    if duration > 0 and end > duration:
        end = duration
        start = max(0.0, end - clip_duration)

    return format_mm_ss(start), format_mm_ss(end), True