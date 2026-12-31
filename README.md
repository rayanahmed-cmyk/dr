# ASCII flowers

Generates `ascii_flowers.mp4`: a bouquet that morphs from a single bloom into a run of vases, drawn in
coloured ASCII above the code that draws it (1080x1920, 30 fps, original music).

- `ascii_player.py`: plays any video as ASCII in a terminal: `python3 ascii_player.py clip.mp4`
- `flowers.py`: the procedural bouquet (edit `K` for colours, vases and timing)
- `make_video.py`: renders the clip to `ascii_flowers.mp4`: `python3 make_video.py`
- `ascii_hand_light.py`: a hand touches the screen and light pours out, filling the screen from one file with no packages:
  `python3 ascii_hand_light.py` (a new PowerShell window on Windows; or add `--browser`, `--float` or `--terminal`)
- `hand_light.py`: a hand touches the screen and light pours out, full-frame ASCII, to `hand_light.mp4`:
  `python3 hand_light.py --audio music.m4a` (hand motion lives in `hand_frames.npz`)

Needs Python 3.10+, numpy, Pillow, ffmpeg and the DejaVu Sans Mono font.
