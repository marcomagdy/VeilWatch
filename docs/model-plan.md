# Plan: a small model for open or closed

For later, if voting squares are not enough. Sizes and counts below are estimates to
start from, not measurements.

The tools for steps 1 to 7 are in [training](../training/README.md). They work for any
fixed camera, not only the veil, so a model gives one probability per class instead of a
single number. Step 8 is built: see [Using a trained model](../README.md#using-a-trained-model).

## When to do it

Run `veilwatch check` on 5 to 10 recorded services first. Note each miss, false firing and
late firing. If voting gets them all right, stop there. If not, those services become
the first test cases, and voting is the score to beat.

## The model

- **Input:** the veil plus a margin, cropped from the frame and scaled to 128x128 color.
- **Output:** one number, the chance that the veil is closed.
- **Shape:** a small convolutional network, 4 or 5 layers, under 500k parameters. Not a
  purely dense one: a person can stand anywhere, and dense layers must relearn each spot.
- **If that falls short:** fine-tune a pre-trained MobileNetV3-Small. It is larger, and
  often needs fewer labels.

## Steps

1. **Label by time.** One CSV for all recordings. About a minute per service.

   ```
   video,start_sec,end_sec,label
   2026-11-01.mp4,0,3735,closed
   2026-11-01.mp4,3738,6000,open
   ```

   `veilwatch check service.mp4` drafts the times. Correct them by eye, most of all where
   someone blocks the veil. Leave out the seconds while it moves.
   Label what the veil is doing, even when a person hides most of it.

2. **Extract frames.** One every 5 seconds, plus every second near a change or while
   someone stands in front. Keep open and closed roughly balanced.

3. **Split by service, never by frame.** Neighboring frames are nearly the same picture,
   so a random split flatters the model. Use about 70% of services to train, 15% to tune
   and 15% to test. Open the test set once, at the end.

4. **Cover the hard cases in every split.** People in front, red vestments, incense,
   lights going up or down, and each veil you use.

5. **Train** in Python with PyTorch. Vary brightness, color, small shifts, and paste
   random blocks over the image to imitate people. A normal CPU should do.

6. **Judge by service, not by frame.** Run the held-out services through the same hold
   times as `run`. Count missed openings, false firings and seconds of delay. Compare with
   voting on the same services.

7. **Export to ONNX** and load it with OpenCV's `dnn` module, so VeilWatch gains no new
   dependency. Check that Python and C++ give the same score on 100 frames. Crop, scaling
   and color order are where they tend to differ.

8. **Plug it in** as `detector = model`. It replaces only `read_veil()`: a high score is
   CLOSED, a low one OPEN, the middle NEITHER. Hold times, schedule and action stay.

9. **Trial run.** Use it with `--dry-run` beside voting for a few services before it
   triggers anything real.

## Order of work

Start with 5 to 10 labeled services and look only at the blocked-veil cases. If the model
does not beat voting there, more variety in the data will likely help more than a bigger
network. Then label up to 20 to 40 services.

## Watch for

- A moved camera, a new veil or new lighting can make it wrong and confident. Add
  examples and retrain.
- The recordings show people. Keep videos, frames and labels out of the repo.
- Save the crop, input size and training services next to each model file.
