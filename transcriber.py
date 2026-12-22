from faster_whisper import WhisperModel


def format_ass_time(seconds: float) -> str:
    total_cs = int(round(max(0.0, seconds) * 100))
    h = total_cs // 360000
    m = (total_cs % 360000) // 6000
    s = (total_cs % 6000) // 100
    cs = total_cs % 100
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def generate_ass_subtitles(
    media_path: str,
    ass_path: str,
    model_size: str = "small",
    language: str = "en",
    words_per_chunk: int = 3,
    initial_prompt: str = "",
):
    lang_param = None if language == "auto" else language
    model = WhisperModel(model_size, device="cpu", compute_type="int8")

    # Kullanıcı terim girdiyse hem hotwords hem prompt olarak besle
    terms = initial_prompt.strip()
    if terms:
        prompt = f"Bu videoda geçen terimler: {terms}" if lang_param == "tr" else f"Terms used: {terms}"
    elif lang_param == "tr":
        prompt = "Doğru noktalama ve yazım kurallarıyla yazılmış Türkçe altyazı."
    elif lang_param == "en":
        prompt = "Accurate English subtitles with proper spelling and punctuation."
    else:
        prompt = None

    segments, _ = model.transcribe(
        media_path,
        language=lang_param,
        word_timestamps=True,
        beam_size=5,                        # Daha isabetli kelime tahmini
        vad_filter=True,                    # Sessizlik ve müzikte uydurma yazıyı engeller
        vad_parameters=dict(min_silence_duration_ms=400),
        condition_on_previous_text=False,   # Tekrar ve kayma hatalarını önler
        multilingual=(lang_param is None),  # auto seçiliyken segment bazlı dil algılar
        hotwords=terms or None,             # Özel terimleri ve yabancı kelimeleri doğru yazar
        initial_prompt=prompt,
    )

    all_words = []
    for segment in segments:
        if segment.words:
            for w in segment.words:
                clean = w.word.strip()
                if clean:
                    all_words.append((w.start, w.end, clean))

    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,78,&H00FFFFFF,&H0000FFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,6,2,2,40,40,420,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    # &H0000FFFF -> Sarı (BGR formatı), &H00FFFFFF -> Beyaz

    lines = [header]
    for i in range(0, len(all_words), words_per_chunk):
        chunk = all_words[i : i + words_per_chunk]
        for active_idx, (w_start, w_end, _) in enumerate(chunk):
            styled_parts = []
            for j, (_, _, text) in enumerate(chunk):
                if j == active_idx:
                    styled_parts.append(r"{\c&H0000FFFF&}" + text + r"{\c&H00FFFFFF&}")
                else:
                    styled_parts.append(text)

            dialogue_text = " ".join(styled_parts)
            start_str = format_ass_time(w_start)
            end_str = format_ass_time(w_end)
            lines.append(f"Dialogue: 0,{start_str},{end_str},Default,,0,0,0,,{dialogue_text}\n")

    with open(ass_path, "w", encoding="utf-8") as f:
        f.writelines(lines)