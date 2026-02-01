# Audacity whisper Transcriber

Transcribe audio tracks locally from an Audacity project (or a multi-track Craig Discord recording)
using OpenAI Whisper. The tool scans a folder of audio files (one track per speaker), transcribes
each, and merges the segments into a single, timestamped transcript with speaker labels. Language
and model size can be selected in the UI.

## Requirements

- Python 3.7+
- FFmpeg on PATH

## Setup

```powershell
.\run.ps1
```

The first run creates a local `.venv` and installs dependencies.

## Usage

### GUI

```powershell
.\run.ps1
```

### CLI

```powershell
.\run.ps1 "C:\path\to\audio\folder"
```

### Input folder

Place all your participant tracks (e.g., `.wav`, `.ogg`, `.mp3`, `.flac`, `.m4a`, `.au`, `.opus`)
in one folder. The tool uses the filename (stem) as the speaker label.

## Notes

- If you get an ffmpeg error, install ffmpeg and restart PowerShell.
- Output is a plain text transcript with timestamps and speaker labels.
