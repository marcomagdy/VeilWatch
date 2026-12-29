"""The whole path, on drawn videos with three classes: nothing here is about veils."""

import csv
import io
import json

import cv2
import pytest

from conftest import draw_video
from watchtrain.cli import main
from watchtrain.video import frames_at

pytestmark = pytest.mark.slow

EXTRA = """
[input]
region = [30, 10, 100, 100]
frame_size = [160, 120]
size = 64
[sample]
every_sec = 1
dense_every_sec = 0.4
dense_window_sec = 4
[train]
arch = "{arch}"
epochs = {epochs}
batch = 32
[decide]
sample_fps = 2
hold_sec = 1.5
threshold = 0.7
"""


@pytest.fixture
def lights(make_task):
    def make(arch="small", epochs=12):
        rows = []
        for i in range(6):
            a, b, c = 12 + i, 24 + i, 36 + i
            draw_video_args = [(0, a, "red"), (a, b, "amber"), (b, c, "green")]
            rows += [f"day{i}.mp4,{s},{e},{label},,{'blocked' if s else ''}" for s, e, label in draw_video_args]
            jobs.append((f"day{i}.mp4", draw_video_args, i))
        root = make_task("\n".join(rows) + "\n", extra=EXTRA.format(arch=arch, epochs=epochs))
        for name, segments, seed in jobs:
            draw_video(root / "videos" / name, segments, seed)
        return root

    jobs = []
    return make


def run(*args):
    assert main([str(a) for a in args]) == 0


def test_train_eval_predict_export(lights, capsys):
    root = lights()
    run("check", root)
    run("extract", root)
    capsys.readouterr()
    run("extract", root)
    assert capsys.readouterr().out.count("up to date") == 6

    run("train", root, "--device", "cpu")
    run("eval", root, "--device", "cpu")
    folder = next((root / "runs").iterdir())
    report = json.loads((folder / "report-val.json").read_text())
    assert min(report["frames"]["recall"].values()) > 0.9
    changes = report["changes"]
    assert (changes["true_changes"], changes["missed"], changes["false"]) == (2, [], [])
    assert all(0 <= d <= 3 for d in changes["delays"])

    # Its own trace, scored as if it came from elsewhere, says the same.
    video = next((folder / "traces").iterdir())
    capsys.readouterr()
    run("score", root, video.stem, video)
    assert "2 of 2 found, 0 missed, 0 false" in capsys.readouterr().out

    run("predict", root, "day0.mp4", "--device", "cpu")
    drafts = list(csv.DictReader(io.StringIO(capsys.readouterr().out)))
    assert [d["label"] for d in drafts] == ["red", "amber", "green"]

    run("export", root)
    info = json.loads((folder / "model.json").read_text())
    assert info["export_check"]["largest_difference"] < 1e-3
    assert info["input"]["region"] == [30, 10, 100, 100]
    assert (folder / "model.onnx").is_file() and not list(folder.glob("*draft*"))

    # A group moved from training to test must not be scored as unseen.
    splits = (root / "splits.csv").read_text()
    (root / "splits.csv").write_text(splits.replace(",train", ",test", 1))
    assert main(["eval", str(root), "--split", "test"]) == 1
    assert "flatter" in capsys.readouterr().err


def test_mobilenet_exports(lights, monkeypatch):
    # Random weights: this checks the layers survive the export, and needs no download.
    import watchtrain.model as model

    real = model._mobilenet
    monkeypatch.setattr(model, "_mobilenet", lambda classes, pretrained: real(classes, False))
    root = lights("mobilenet_v3_small", 1)
    run("extract", root)
    run("train", root, "--device", "cpu")
    run("export", root)


def test_frames_follow_media_time(tmp_path):
    draw_video(tmp_path / "v.mp4", [(0, 4, "red")], 0)
    assert [round(t, 2) for t, _ in frames_at(tmp_path / "v.mp4", [0, 0.5, 0.55, 3, 99])] == [0, 0.6, 3]


def test_preview_and_wrong_frame_shape(lights, capsys, tmp_path):
    root = lights()
    out = tmp_path / "p.png"
    run("preview", root, "day0.mp4", "--at", "0:05", "--out", out)
    assert cv2.imread(str(tmp_path / "p-input.png")).shape == (64, 64, 3)
    toml = root / "task.toml"
    toml.write_text(toml.read_text().replace("[160, 120]", "[320, 180]"))
    assert main(["extract", str(root)]) == 1
    assert "160x120" in capsys.readouterr().err
