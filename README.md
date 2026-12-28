# ASCII flowers

Generates `ascii_flowers.mp4`: a bouquet that morphs from a single bloom into a run of vases, drawn in
coloured ASCII above the code that draws it (1080x1920, 30 fps, original music).

- `ascii_player.py`: plays any video as ASCII in a terminal: `python3 ascii_player.py clip.mp4`
- `flowers.py`: the procedural bouquet (edit `K` for colours, vases and timing)
- `make_video.py`: renders the clip to `ascii_flowers.mp4`: `python3 make_video.py`

Needs Python 3.10+, numpy, Pillow, ffmpeg and a monospace font (DejaVu Sans Mono,
Consolas or Menlo).
