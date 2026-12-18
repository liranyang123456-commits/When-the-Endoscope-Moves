# Submission media

- `slides.pptx`: 16-slide 16:9 deck (narration in speaker notes)
- `narration.md`: per-slide narration script
- `video.mp4`: 1920x1080 narrated video with burned-in subtitles (Windows SAPI voice "Microsoft David Desktop")
- `content.py`: slide text, tables and narration (numbers from `paper/main_InformationFusion.pdf`)
- `make_slides.py`: converts `paper/figs/*.pdf` to `figs/*.png` (PyMuPDF, 200 dpi), builds `slides.pptx` and `frames/*.png`
- `make_video.py`: TTS per sentence, subtitle frames, ffmpeg concat into `video.mp4` (`build/` holds intermediates)
- `make_narration.py`: writes `narration.md`

## Regenerate

    pip install pymupdf python-pptx pillow imageio-ffmpeg
    python make_slides.py
    python make_narration.py
    python make_video.py     # set $env:TTS_RATE=1 to speak faster
