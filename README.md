# veilwatch

Watches a fixed rectangle of a video feed. When the crimson veil in that rectangle
opens, it runs a command.

It needs no machine learning. Each sample measures the share of crimson pixels in the
rectangle. A small state machine turns that number into CLOSED or OPEN. A reading must
hold for a few seconds before the state changes, so a person walking past or a deacon
censing does not count as an opening.

## Build

Needs CMake 3.16+, a C++17 compiler and OpenCV 4.

```bash
# Debian / Ubuntu
sudo apt install cmake g++ libopencv-dev
```

```bash
# macOS
brew install cmake opencv
```

```bash
cmake -S . -B build
cmake --build build -j
```

The binary is `build/veilwatch`.

## Set up

1. Copy `config/veilwatch.conf` and set `source` to your camera or OBS output.
2. Pick the veil rectangle while the veil is **closed**:

   ```bash
   build/veilwatch calibrate -c veilwatch.conf
   ```

   Drag a box over the veil and press ENTER. Keep it on a plain part of the veil, high
   enough to miss heads. The rectangle is saved to the config, and the colors it found
   are printed.

   On a machine with no screen, save a frame, read the coordinates in an image editor,
   then pass them in:

   ```bash
   build/veilwatch calibrate -c veilwatch.conf --save-frame frame.jpg
   ```

   ```bash
   build/veilwatch calibrate -c veilwatch.conf --roi 830,210,240,300
   ```

   To work from a screenshot instead of the stream, add `--image screenshot.png`.

3. Check an **open** frame with the same rectangle (`--image open.png` or `--at SECONDS`
   in a recording). The closed red share should be well above `closed_threshold` and the
   open share well below `open_threshold`.

4. Watch with a preview to confirm:

   ```bash
   build/veilwatch run -c veilwatch.conf --preview --verbose --dry-run
   ```

## Run

```bash
build/veilwatch run -c veilwatch.conf
```

It fires only on a CLOSED to OPEN change it saw itself. If it starts while the veil is
already open, it waits for the veil to close and open again.

Options for `run`:

| Option | Effect |
| --- | --- |
| `--source SRC` | Override the source in the config |
| `--preview` | Show the frame, the rectangle and the red mask. `q` quits |
| `--verbose` | Log every sample |
| `--trace FILE.csv` | Write every sample to CSV, for tuning |
| `--ignore-schedule` | Ignore days and hours (for testing) |
| `--dry-run` | Log the trigger but run no command |

## Tuning

Record a service and run it through with a trace:

```bash
build/veilwatch run -c veilwatch.conf --source service.mp4 --ignore-schedule --dry-run --trace t.csv
```

A file is read as fast as the machine allows, so a full service takes about a minute.
Open `t.csv` in a spreadsheet and chart `red_share`.

- **The open state never registers:** warm colors behind the veil (gold, wood, brown)
  sit close to red. Narrow the hue range first (`hue_low_max = 5`, `hue_high_min = 170`),
  then raise `sat_min`. Loosen `open_threshold` only as a last resort.
- **The closed share is low:** the range is too narrow for your veil, or the lighting is
  dim. Use the hue that calibrate printed. Lower `val_min` for a dark veil.
- **False openings:** raise `open_hold_sec`, or move the rectangle away from where
  people stand.

## Sources

- **IP camera:** `rtsp://user:pass@192.168.1.50:554/stream1`. TCP transport is used by default.
- **OBS on the same machine:** start the OBS Virtual Camera and use its device index (`0`, `1`, ...).
- **OBS over the network:** set OBS to record or stream to `srt://HOST:9000` or
  `udp://HOST:5000` and use that same address as the source.
- **YouTube, for testing only:** get the direct stream address with
  [yt-dlp](https://github.com/yt-dlp/yt-dlp), then pass it in:

  ```bash
  build/veilwatch run -c veilwatch.conf --source "$(yt-dlp -g -f 'best[height<=720]' URL)" --dry-run --preview
  ```

  A public stream runs 10 to 30 seconds behind real time. Use the local feed in production.

If a live stream drops, veilwatch reconnects on its own with a growing backoff (up to 30 s).

## The action

`on_open_command` runs through `/bin/sh` in the background. These variables are set for it:

| Variable | Value |
| --- | --- |
| `VEILWATCH_EVENT` | `opened` |
| `VEILWATCH_TIME` | Local time, `YYYY-MM-DD HH:MM:SS` |
| `VEILWATCH_RED_SHARE` | Red share at the moment it fired |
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

- The camera must not move. If it pans, zooms or switches angle, recalibrate.
- POSIX only for now (Linux, macOS). Porting to Windows means replacing `posix_spawn`
  and `localtime_r` in `action.cpp`, `schedule.cpp` and `log.h`.
- Built with `-fno-exceptions -fno-rtti`. OpenCV can still throw from inside itself on
  misuse. The code checks its inputs before every OpenCV call that could throw. If OpenCV
  throws anyway, the program stops, so run it under a supervisor (systemd or launchd)
  that restarts it.
