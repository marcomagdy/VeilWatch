# veilwatch

Watches a few small squares on the veil in a video feed. When the veil opens, it runs a
command.

By default it needs no machine learning. Each sample measures the share of crimson pixels in every
square, and the squares vote. A person in front of the veil blocks some squares, and the
rest outvote them. A verdict must hold for a few seconds before the state changes, so
someone walking past does not count as an opening.

If voting is not enough, it can [use a trained model](#using-a-trained-model) instead.

## Build

Needs CMake 3.25+ for the presets (3.16+ without them), a C++17 compiler and OpenCV 4.

```bash
# Debian / Ubuntu
sudo apt install cmake g++ libopencv-dev
```

```bash
# macOS
brew install cmake opencv
```

```bash
cmake --workflow release
```

The binary is `build/release/veilwatch`.

For a debug build with AddressSanitizer and UndefinedBehaviorSanitizer:

```bash
cmake --workflow debug
```

The binary is `build/debug/veilwatch`.

### Windows

Needs Visual Studio 2022 with the C++ workload, and OpenCV 4 or later. Point
`OpenCV_DIR` at the folder that holds `OpenCVConfig.cmake`, then build. In PowerShell:

```powershell
$env:OpenCV_DIR = "C:\opencv\build"
cmake --workflow release
```

The binary is `build\release\veilwatch.exe`. Add the folder with the OpenCV DLLs to
`PATH` before running it. The debug preset has AddressSanitizer only, since MSVC has no
UndefinedBehaviorSanitizer.

For a single `veilwatch.exe` with OpenCV, FFmpeg and the C++ runtime inside, clone
[vcpkg](https://github.com/microsoft/vcpkg), run its `bootstrap-vcpkg.bat` and point
`VCPKG_ROOT` at it. The first build compiles OpenCV and FFmpeg, so it is slow:

```powershell
$env:VCPKG_ROOT = "C:\src\vcpkg"
cmake --workflow windows-static
```

The binary is `build\windows-static\veilwatch.exe`. The Windows workflow on GitHub Actions
builds and tests the same thing. Download it from the run's artifacts.

## Set up

1. Copy `config/veilwatch.conf` and set `source` to your camera or OBS output.
2. Pick the squares while the veil is **closed** and nobody is in front of it:

   ```bash
   build/release/veilwatch calibrate -c veilwatch.conf
   ```

   Drag a square and press ENTER to add it. Repeat, then press ENTER without dragging to
   finish. This replaces any squares already in the config. See
   [Placing the squares](#placing-the-squares).

   On a machine with no screen, save a frame, read the coordinates in an image editor,
   then pass `--roi` once per square:

   ```bash
   build/release/veilwatch calibrate -c veilwatch.conf --save-frame frame.jpg
   ```

   ```bash
   build/release/veilwatch calibrate -c veilwatch.conf --roi 830,210,60,90 --roi 830,400,60,90 --roi 1010,210,60,90
   ```

   To work from a screenshot instead of the stream, add `--image screenshot.png`.

3. Check that the closed and open states are far apart:

   ```bash
   build/release/veilwatch check -c veilwatch.conf open.png
   ```

   See [Check](#check). Then watch with a preview to confirm:

   ```bash
   build/release/veilwatch run -c veilwatch.conf --preview --verbose --dry-run
   ```

## Placing the squares

- Use 5 to 7. With fewer, one person can sway the vote.
- Spread them so one person cannot cover more than two. Go wide and high: both side
  bands, above head height where you can.
- Keep each on plain fabric, off embroidery and lettering.
- Do not overlap them. It is allowed and nothing breaks, but squares that share fabric
  are blocked together, so one person takes two votes. Leave gaps between them.
- They need not be the same size, or square. Each one gets one vote whatever its size.
- Avoid the spot where the open veil gathers. It stays red there and votes CLOSED.

## How the vote works

| Setting | Default | Meaning |
| --- | --- | --- |
| `closed_threshold` | `0.60` | A square this red votes CLOSED |
| `open_threshold` | `0.25` | A square with this little red votes OPEN |
| `closed_votes` | more than half | Votes needed for CLOSED |
| `open_votes` | four in five, rounded up | Votes needed for OPEN |

With 6 squares that is 4 votes for CLOSED and 5 for OPEN. OPEN asks for more because a
person hides some of the red, while an opening takes nearly all of it. When neither side
has enough, nothing changes and the last state stands.

A single square works too. It decides alone.

## Check

`check` tests the saved squares and colors. It never changes the config.

| Command | What it does |
| --- | --- |
| `check -c CONF frame.png` | Rates one image: CLOSED, OPEN or NEITHER |
| `check -c CONF video.mp4 --verbose` | Prints every sample as the video is scanned: time, average red share, votes, verdict, state and each square's share |
| `check -c CONF service.mp4 --at 3735` | Rates the frame at 3735 s (1:02:15) |
| `check -c CONF service.mp4` | Runs the whole video and lists every change, and where it would fire |

It prints how each square votes. Add `--save-frame out.png` to save the frame with every
pixel counted as red painted green, and each square outlined by its vote. On a whole video it saves the frame where it would fire. This is the quickest way
to see what the colors catch and what they miss.

Check three frames: closed, open, and closed with someone in front. The first should read
CLOSED and the second OPEN, with every square agreeing. The third should read CLOSED or
NEITHER, never OPEN. If it reads OPEN, spread the squares out more.

Images must be full, uncropped frames from the same stream. Calibrate records the frame
size, and `check` and `run` warn when a frame differs.

## Using a trained model

A model learns from your own recordings what an open and a closed veil look like. Train and
export one with the [training tools](training/README.md), then set two keys:

```
detector = model
model_file = /path/to/model.onnx
```

- Keep `model.json` in the same folder as `model.onnx`. It holds the class names, the part
  of the frame to look at, and how sure the model must be (`threshold`).
- The model needs classes named `closed` and `open`. Any other class, such as `other` for
  a zoomed camera, takes no side: the last state stands. So does an unsure answer.
- Have an `other` class, and set `flat_class = "other"` when training. Without it, a model
  may take the flat gray picture of a lost signal for an open veil.
- If the veil opens while the camera is zoomed in, it fires once the veil is back in view.
- The squares, colors and vote settings are ignored. Hold times, schedule and action work
  the same, and so do `check`, `run` and their options. There is no need to calibrate.
- Frames can be any size with the shape (16:9, for example) the model was trained on.
- It needs OpenCV 4.10 or later. OpenCV 4.6, which Ubuntu 24.04 and Debian 12 install,
  cannot load these models. Voting works there.

Test it on a recording, then use `run --dry-run` for a few services before it triggers
anything real:

```bash
build/release/veilwatch check -c veilwatch.conf service.mp4
```

To compare it with voting, make a second config with `detector = votes` and its own
`state_file`, and run both.

## Run

```bash
build/release/veilwatch run -c veilwatch.conf
```

It fires only on a CLOSED to OPEN change it saw itself. If it starts while the veil is
already open, it waits for the veil to close and open again.

Options for `run`:

| Option | Effect |
| --- | --- |
| `--source SRC` | Override the source in the config |
| `--preview` | Open two resizable windows: the squares with their votes, and the pixels counted as red. `q` quits |
| `--verbose` | Log every sample |
| `--trace FILE.csv` | Write every sample to CSV, for tuning |
| `--ignore-schedule` | Ignore days and hours (for testing) |
| `--dry-run` | Log the trigger but run no command |

## Tuning

Record a service and run it through with a trace:

```bash
build/release/veilwatch run -c veilwatch.conf --source service.mp4 --ignore-schedule --dry-run --trace t.csv
```

A file is read as fast as the machine allows, so a full service takes about a minute.
Open `t.csv` in a spreadsheet. `red_share` is the average, and `square_1` onward show
each square, so a bad one stands out. With a model it has the chance of each class instead.

- **The open state never registers:** warm colors behind the veil (gold, wood, brown)
  sit close to red. Narrow the hue range first (`hue_low_max = 5`, `hue_high_min = 170`),
  then raise `sat_min`. Loosen `open_threshold` only as a last resort.
- **The closed share is low:** the range is too narrow for your veil, or the lighting is
  dim. Use the hue that calibrate printed. Lower `val_min` for a dark veil.
- **False openings:** spread the squares wider or higher, add more, or raise `open_votes`.
  Raise `open_hold_sec` if people only pass by.
- **The opening is missed:** one square may still see red when the veil is open. Run
  `check` on an open frame, then move that square or lower `open_votes`.

## Sources

- **IP camera:** `rtsp://user:pass@192.168.1.50:554/stream1`. TCP transport is used by default.
- **OBS on the same machine:** start the OBS Virtual Camera and use its device index (`0`, `1`, ...).
- **OBS over the network:** set OBS to record or stream to `srt://HOST:9000` or
  `udp://HOST:5000` and use that same address as the source.
- **YouTube, for testing only:** get the direct stream address with
  [yt-dlp](https://github.com/yt-dlp/yt-dlp), then pass it in:

  ```bash
  build/release/veilwatch run -c veilwatch.conf --source "$(yt-dlp -g -f 'best[height<=720]' URL)" --dry-run --preview
  ```

  A public stream runs 10 to 30 seconds behind real time. Use the local feed in production.

If a live stream drops, veilwatch reconnects on its own with a growing backoff (up to 30 s).

## The action

`on_open_command` runs in the background through `/bin/sh`, or `cmd.exe` on Windows. These
variables are set for it (write `$NAME` in `sh`, `%NAME%` in `cmd.exe`):

| Variable | Value |
| --- | --- |
| `VEILWATCH_EVENT` | `opened` |
| `VEILWATCH_TIME` | Local time, `YYYY-MM-DD HH:MM:SS` |
| `VEILWATCH_RED_SHARE` | Average red share of the squares when it fired. Empty with a model |
| `VEILWATCH_SNAPSHOT` | Path of the saved JPEG, or empty |

## When it fires

| Key | Meaning |
| --- | --- |
| `trigger_mode` | `first_of_day` (default) or `every` |
| `day_start` | When the "day" rolls over. Default `03:00` |
| `active_days` | `all`, or a list like `sun,sat` |
| `active_from`, `active_until` | Local hours to watch. A window can wrap past midnight |
| `state_file` | Remembers the last firing day, so a restart does not fire twice |

To fire again on the same day (after a test, for example), delete the state file.

## Limits

- A person who covers nearly every square still looks like an opening. If squares cannot
  be placed to avoid that, [train a model](#using-a-trained-model).
- A model can be wrong and sure of it when it sees something new. Add such recordings to
  its training.
- The camera must not move. If it pans, zooms or switches angle, recalibrate.
- Built with exceptions and RTTI off, except `src/model.cpp`, which catches the errors
  OpenCV throws on a damaged model. OpenCV can still throw from inside itself on
  misuse. The code checks its inputs before every OpenCV call that could throw. If OpenCV
  throws anyway, the program stops, so run it under a supervisor (systemd, launchd or a
  Windows service wrapper)
  that restarts it.
