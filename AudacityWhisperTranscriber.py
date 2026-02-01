#!/usr/bin/env python3
"""
Transcribe a folder of raw audio tracks (e.g., from craig.chat) in Dutch using OpenAI Whisper,
producing a single timestamped transcript with speaker labels, with progress indicators.

Requirements:
  - Python 3.7+
  - pip install pydub whisper tqdm
  - FFmpeg installed
  - tkinter (for folder selection GUI)

Usage:
  python craig_transcriber.py    # GUI to pick audio folder
  python craig_transcriber.py /path/to/audio_folder

Place all your participant tracks (e.g. .wav, .ogg, .mp3, .opus) in one folder.
The script will load each, transcribe in Dutch (using Whisper "tiny" for speed), and merge segments chronologically.
"""
import sys
import os
import shutil
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, ttk
import whisper
from tqdm import tqdm
import threading
import time
import queue

# Supported audio file extensions
SUPPORTED_EXTS = ('.wav', '.ogg', '.mp3', '.flac', '.m4a', '.au', '.opus')
MODEL_CHOICES = ("tiny", "base", "small", "medium", "large", "large-v3")


def select_folder():
    root = tk.Tk()
    root.withdraw()
    folder = filedialog.askdirectory(title="Select folder with audio tracks")
    if not folder:
        print("No folder selected. Exiting.")
        sys.exit(0)
    return Path(folder)


def load_tracks(folder: Path):
    tracks = []
    for f in sorted(folder.iterdir()):
        if f.suffix.lower() in SUPPORTED_EXTS:
            tracks.append((f.stem, str(f)))
    if not tracks:
        print(f"No audio files with extensions {SUPPORTED_EXTS} found in {folder}")
        sys.exit(1)
    print(f"Found {len(tracks)} track(s) in folder: {folder}")
    return tracks


def spinner(msg):
    """Simple console spinner"""
    for ch in '|/-\\':
        sys.stdout.write(f"{msg} {ch}")
        sys.stdout.flush()
        sys.stdout.write('\r')
        time.sleep(0.1)


def ensure_ffmpeg():
    """
    Ensure ffmpeg is on PATH. Returns True when available.
    """
    if shutil.which("ffmpeg"):
        return True

    local = Path(os.environ.get("LOCALAPPDATA", ""))
    candidates = [
        local / "Programs" / "ffmpeg" / "bin" / "ffmpeg.exe",
        Path("C:/ffmpeg/bin/ffmpeg.exe"),
    ]
    for c in candidates:
        if c.is_file():
            os.environ["PATH"] = f"{c.parent};{os.environ.get('PATH', '')}"
            return True

    winget_root = local / "Microsoft" / "WinGet" / "Packages"
    if winget_root.is_dir():
        patterns = [
            "Gyan.FFmpeg*\\ffmpeg-*\\bin\\ffmpeg.exe",
            "Gyan.FFmpeg*\\ffmpeg-*-full_build\\bin\\ffmpeg.exe",
        ]
        for pat in patterns:
            for p in winget_root.glob(pat):
                if p.is_file():
                    os.environ["PATH"] = f"{p.parent};{os.environ.get('PATH', '')}"
                    return True

    return False


def transcribe_tracks(track_list, model_name='tiny', lang='nl', max_seconds=None, use_tqdm=True, progress_cb=None, progress_state_cb=None):
    """
    Transcribe each track using the lightweight Whisper model for speed, showing progress.
    """
    if progress_cb:
        progress_cb(f"Loading Whisper model '{model_name}'...")
    else:
        print(f"Loading Whisper model '{model_name}'...")
    if progress_state_cb:
        progress_state_cb({"stage": "load_model", "current": 0, "total": len(track_list)})
    model = whisper.load_model(model_name)
    segments = []

    iterator = tqdm(track_list, desc="Transcribing tracks", unit="track") if use_tqdm else track_list
    for idx, (speaker, path) in enumerate(iterator, start=1):
        if progress_cb:
            progress_cb(f"Processing '{speaker}'...")
        else:
            tqdm.write(f"Processing '{speaker}'...")
        if progress_state_cb:
            progress_state_cb({"stage": "track_start", "current": idx, "total": len(track_list), "speaker": speaker})
        # start spinner thread
        done = threading.Event()

        def spin_loop():
            while not done.is_set():
                if progress_cb:
                    progress_cb(f"Transcribing {speaker} ...")
                    time.sleep(0.4)
                else:
                    spinner(f"Transcribing {speaker}")
        t = threading.Thread(target=spin_loop)
        t.start()

        try:
            if max_seconds:
                audio = whisper.load_audio(path)
                audio = audio[:int(max_seconds * whisper.audio.SAMPLE_RATE)]
                result = model.transcribe(audio, language=lang)
            else:
                result = model.transcribe(path, language=lang)
        finally:
            done.set()
            t.join()
            if progress_state_cb:
                progress_state_cb({"stage": "track_done", "current": idx, "total": len(track_list), "speaker": speaker})

        for seg in result.get('segments', []):
            segments.append({
                'start': seg['start'],
                'end': seg['end'],
                'speaker': speaker,
                'text': seg['text'].strip()
            })
    segments.sort(key=lambda x: x['start'])
    return segments


def save_transcript(segments, out_file='transcript.txt', use_tqdm=True, progress_cb=None):
    if progress_cb:
        progress_cb(f"Writing transcript to '{out_file}' ({len(segments)} segments)...")
    else:
        print(f"Writing transcript to '{out_file}' ({len(segments)} segments)...")
    with open(out_file, 'w', encoding='utf-8') as f:
        iterator = tqdm(segments, desc="Writing lines", unit="line") if use_tqdm else segments
        for s in iterator:
            f.write(f"[{s['start']:.2f}-{s['end']:.2f}] ({s['speaker']}) {s['text']}\n")
    if progress_cb:
        progress_cb(f"Transcript saved to {out_file}")
    else:
        print(f"Transcript saved to {out_file}")


def gui_main():
    root = tk.Tk()
    root.title("Audacity Whisper Transcriber")

    q = queue.Queue()

    def log(msg):
        q.put(("log", msg))

    def update_progress(info):
        q.put(("progress", info))

    def pump_log():
        try:
            while True:
                item = q.get_nowait()
                if isinstance(item, tuple) and len(item) == 2 and item[0] == "progress":
                    info = item[1] or {}
                    total = int(info.get("total") or 0)
                    current = int(info.get("current") or 0)
                    speaker = info.get("speaker") or ""
                    stage = info.get("stage") or ""
                    if total > 0:
                        progress_bar.configure(maximum=total)
                        progress_var.set(current)
                        if stage == "load_model":
                            progress_text_var.set("Loading model...")
                        else:
                            progress_text_var.set(f"{current}/{total} {speaker}".strip())
                    else:
                        progress_var.set(0)
                        progress_text_var.set("")
                else:
                    msg = item[1] if isinstance(item, tuple) else item
                    log_text.configure(state="normal")
                    log_text.insert("end", msg + "\n")
                    log_text.see("end")
                    log_text.configure(state="disabled")
        except queue.Empty:
            pass
        root.after(200, pump_log)

    def browse_folder():
        folder = filedialog.askdirectory(title="Select folder with audio tracks")
        if folder:
            folder_var.set(folder)

    def browse_output():
        path = filedialog.asksaveasfilename(
            title="Save transcript as",
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")]
        )
        if path:
            output_var.set(path)

    def set_busy(is_busy):
        if is_busy:
            start_btn.configure(state="disabled")
            status_var.set("Working...")
            progress_var.set(0)
            progress_text_var.set("")
        else:
            start_btn.configure(state="normal")
            status_var.set("Ready")

    def run_transcription():
        folder = folder_var.get().strip()
        if not folder:
            log("Select a folder first.")
            set_busy(False)
            return
        if not ensure_ffmpeg():
            log("ffmpeg not found. Restart PowerShell or add ffmpeg to PATH.")
            set_busy(False)
            return
        output_path = output_var.get().strip() or "transcript.txt"
        model_name = model_var.get().strip() or "tiny"
        language = lang_var.get().strip() or "nl"
        duration_label = duration_var.get()
        max_seconds = None
        if duration_label == "5 min":
            max_seconds = 5 * 60
        elif duration_label == "10 min":
            max_seconds = 10 * 60

        try:
            track_list = load_tracks(Path(folder))
            segments = transcribe_tracks(
                track_list,
                model_name=model_name,
                lang=language,
                max_seconds=max_seconds,
                use_tqdm=False,
                progress_cb=log,
                progress_state_cb=update_progress
            )
            save_transcript(
                segments,
                out_file=output_path,
                use_tqdm=False,
                progress_cb=log
            )
        except Exception as exc:
            log(f"Error: {exc}")
        finally:
            set_busy(False)

    def on_start():
        set_busy(True)
        t = threading.Thread(target=run_transcription, daemon=True)
        t.start()

    folder_var = tk.StringVar()
    output_var = tk.StringVar(value="transcript.txt")
    model_var = tk.StringVar(value="tiny")
    lang_var = tk.StringVar(value="nl")
    duration_var = tk.StringVar(value="All")
    status_var = tk.StringVar(value="Ready")
    progress_var = tk.IntVar(value=0)
    progress_text_var = tk.StringVar(value="")

    frm = tk.Frame(root, padx=10, pady=10)
    frm.pack(fill="both", expand=True)

    tk.Label(frm, text="Audio folder").grid(row=0, column=0, sticky="w")
    tk.Entry(frm, textvariable=folder_var, width=60).grid(row=0, column=1, sticky="we", padx=5)
    tk.Button(frm, text="Browse", command=browse_folder).grid(row=0, column=2)

    tk.Label(frm, text="Output file").grid(row=1, column=0, sticky="w")
    tk.Entry(frm, textvariable=output_var, width=60).grid(row=1, column=1, sticky="we", padx=5)
    tk.Button(frm, text="Browse", command=browse_output).grid(row=1, column=2)

    tk.Label(frm, text="Model").grid(row=2, column=0, sticky="w")
    model_box = ttk.Combobox(frm, textvariable=model_var, values=MODEL_CHOICES, width=18, state="readonly")
    model_box.grid(row=2, column=1, sticky="w", padx=5)
    tk.Label(frm, text="Duration").grid(row=3, column=0, sticky="w")
    duration_box = ttk.Combobox(frm, textvariable=duration_var, values=("All", "5 min", "10 min"), width=18, state="readonly")
    duration_box.grid(row=3, column=1, sticky="w", padx=5)
    tk.Label(frm, text="Language").grid(row=2, column=1, sticky="e")
    tk.Entry(frm, textvariable=lang_var, width=10).grid(row=2, column=2, sticky="w")

    start_btn = tk.Button(frm, text="Start transcription", command=on_start)
    start_btn.grid(row=4, column=0, columnspan=3, pady=8)

    log_text = tk.Text(frm, height=12, state="disabled")
    log_text.grid(row=5, column=0, columnspan=3, sticky="nsew")

    progress_bar = ttk.Progressbar(frm, variable=progress_var)
    progress_bar.grid(row=6, column=0, columnspan=3, sticky="we", pady=(6, 0))

    progress_lbl = tk.Label(frm, textvariable=progress_text_var, anchor="w")
    progress_lbl.grid(row=7, column=0, columnspan=3, sticky="we")

    status_lbl = tk.Label(frm, textvariable=status_var, anchor="w")
    status_lbl.grid(row=8, column=0, columnspan=3, sticky="we", pady=(6, 0))

    frm.columnconfigure(1, weight=1)
    frm.rowconfigure(5, weight=1)

    pump_log()
    root.mainloop()


def main():
    # Determine folder input
    if len(sys.argv) == 2:
        folder = Path(sys.argv[1])
        if not folder.is_dir():
            print(f"Provided path is not a directory: {folder}")
            sys.exit(1)
        if not ensure_ffmpeg():
            print("ffmpeg not found. Restart PowerShell or add ffmpeg to PATH.")
            sys.exit(1)
    else:
        gui_main()
        return

    # Load audio tracks
    track_list = load_tracks(folder)
    # Transcribe using tiny model for faster processing with progress bars
    segments = transcribe_tracks(track_list)
    save_transcript(segments)

if __name__ == '__main__':
    main()
