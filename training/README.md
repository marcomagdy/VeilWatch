# watchtrain

Trains a small image classifier from recordings, for a camera that does not move. You say
what the answers can be and when each one is true. It can tell open from closed, or on
from off, or empty from half full from full. Nothing in it is about veils.

Each question is a **task**: one folder with its own classes, region, labels and models.
A new use is a new folder, not new code.

It answers "which one of these is it now?" It does not find or count objects, and it
does not give several answers at once. For two questions, make two tasks.

## Set up

Needs [uv](https://docs.astral.sh/uv/). It installs Python and PyTorch into `.venv` here.

```bash
cd training
uv sync
```

## Make a model

Recordings show people. Keep task folders out of the repo. `training/tasks/` is ignored
by git, and any other folder works too.

1. **Start a task** with the answers it can give:

   ```bash
   uv run watchtrain init tasks/veil closed open
   ```

2. **Set the region.** Copy the recordings to `tasks/veil/videos`, set `region` and
   `frame_size` in `task.toml`, and look at the result:

   ```bash
   uv run watchtrain preview tasks/veil 2026-11-01.mp4 --at 1:02:15
   ```

   Recordings of another resolution are fine if the picture has the same shape and the
   camera the same view: the region scales. Leave out stretches where the camera zooms.

3. **Label by time** in `labels.csv`. Times are seconds or `H:MM:SS`.

   ```
   video,start_sec,end_sec,label,group,tags
   2026-11-01.mp4,0,1:02:15,closed,,
   2026-11-01.mp4,1:02:18,1:40:00,open,,blocked
   ```

   Leave out the seconds in between, and anything you are not sure of. `group` and `tags`
   may be empty:

   - `group` joins videos of one session, so they stay in one split. Default: the video.
   - `tags` mark hard cases, separated by spaces. `eval` reports each on its own. List a
     tag in `dense_tags` to take more frames of it.
   - Have a class such as `other` for a zoomed camera or a screen share. Set
     `flat_class = "other"` in `[augment]` to also train on drawn pictures of one flat
     color, as when the signal is lost. Without it, the model may be sure of a wrong answer
     there.

4. **Check, extract, train, judge:**

   ```bash
   uv run watchtrain check tasks/veil
   uv run watchtrain extract tasks/veil
   uv run watchtrain train tasks/veil
   uv run watchtrain eval tasks/veil
   ```

   `extract` redoes only the videos whose labels or settings changed. The frames are plain
   PNG files in `frames/`, worth a look before training.

5. **Tune** `threshold` and the hold times in `task.toml`, and run `eval` again. They need
   no new training. When everything is settled, open the test split once:

   ```bash
   uv run watchtrain eval tasks/veil --split test
   ```

6. **Export:**

   ```bash
   uv run watchtrain export tasks/veil
   ```

`predict` runs a model on a new video and prints draft labels to correct, which makes
each round of labeling quicker than the last.

## Compare with another detector

`score` judges any trace with `t_sec` and `state` columns by the same rules as `eval`.
`veilwatch run --trace` writes one:

```bash
veilwatch run -c veilwatch.conf --source service.mp4 --ignore-schedule --dry-run --trace t.csv
uv run watchtrain score tasks/veil service.mp4 t.csv
```

## How it judges

`eval` runs the model over whole videos with the hold times applied, and compares the
state changes with the labels:

- **Found:** the state changed to the right class. The delay counts from the start of the
  new label, so it is negative if the change was caught halfway.
- **Missed:** it never did, while that label lasted.
- **False:** it changed to a class that the label there contradicts.
- **Not labeled there:** it changed where nothing is labeled, so nobody can say.

## Splits

Groups go to `train`, `val` (tuning) or `test`, never single frames: neighboring frames are
nearly the same picture. The first two groups go to train and val, the third to test.
`splits.csv` remembers the choice, so a test group never slips into training later. Edit
it to move a group. `check` warns when a split lacks a class or a tag.

## Files in a task

| Path | What it is |
| --- | --- |
| `task.toml` | Classes, region and settings |
| `labels.csv` | The labels |
| `splits.csv` | Which group is in which split |
| `videos/` | The recordings |
| `frames/` | Extracted frames. Safe to delete |
| `runs/DATE-TIME/` | One trained model: weights, history, reports, traces, export |

## Use the model

`model.onnx` runs in OpenCV's `dnn` module, with no PyTorch. `model.json` says how to feed
it. The steps must match:

1. Crop `input.region`. It was measured on a frame of `input.frame_size`. For another
   resolution of the same shape, scale its left, right, top and bottom edges, rounding down.
2. `cv::resize` to `input.size` squared, with `cv::INTER_AREA`.
3. `cv::dnn::blobFromImage(crop, 1.0 / 255, cv::Size(), cv::Scalar(), true)`. The last
   argument swaps BGR to RGB. Nothing else to normalize: the model does that itself.
4. The output is one probability per class, in the order of `classes`. Below
   `decide.threshold`, take no side.

`export` compares PyTorch with OpenCV's Python build on up to 100 real frames, and writes
no `model.onnx` if they differ. A C++ caller still needs its own check.

## Tests

```bash
uv run pytest                  # everything
uv run pytest -m "not slow"    # without training a model
```
