import pytest
import torch

from watchtrain.errors import UserError
from watchtrain.evaluate import read_trace
from watchtrain.events import Change, Tracker, answer, changes_of, score
from watchtrain.extract import plan_times
from watchtrain.labels import Segment, VideoLabels, load_labels, parse_time
from watchtrain.model import build, parameter_count
from watchtrain.splits import assign, load_splits
from watchtrain.task import AugmentConfig, DecideConfig, InputConfig, SampleConfig, SplitConfig, init_task, load_task
from watchtrain.train import augment, balanced, flat_pictures
from watchtrain.video import region_in


def test_times():
    assert parse_time("3735") == 3735
    assert parse_time("1:02:15") == 3735
    assert parse_time("2:03.5") == 123.5
    for bad in ("", "a", "1:75", "-3", "1:2:3:4", "nan", "inf"):
        with pytest.raises(ValueError):
            parse_time(bad)


@pytest.mark.parametrize(
    "extra, message",
    [
        ("[input]\nregion = [0, 0, 10, 10]", "frame_size"),
        ("[input]\nregion = [90, 0, 20, 10]\nframe_size = [100, 100]", "outside"),
        ("[input]\nsize = 'big'", "wrong type"),
        ("[train]\nepoch = 3", "unknown key"),
        ("[split]\ntrain = 0.9", "add up"),
        ("[decide]\nthreshold = 0.4", "threshold"),
        ("[decide.hold_by_class]\nblue = 3", "unknown class"),
        ("[nope]", "unknown key"),
    ],
)
def test_bad_task(make_task, extra, message):
    with pytest.raises(UserError, match=message):
        load_task(make_task(extra=extra))


def test_init_never_overwrites(make_task):
    root = make_task()
    with pytest.raises(UserError, match="already"):
        init_task(root, ["a", "b"])


def test_labels(make_task):
    task = load_task(make_task("b.mp4,0:10,20,green,sunday,\na.mp4,5,9,red,,dark; blocked\na.mp4,0,5,amber,,\n"))
    b, a = load_labels(task)
    assert (b.group, a.group) == ("sunday", "a.mp4")
    assert [s.label for s in a.segments] == ["amber", "red"]
    assert a.at(5).tags == ("dark", "blocked")
    assert a.at(9) is None


@pytest.mark.parametrize(
    "rows, message",
    [
        ("a.mp4,0,5,blue,,", "unknown label"),
        ("a.mp4,5,5,red,,", "after the start"),
        ("a.mp4,x,5,red,,", "seconds"),
        ("a.mp4,0,5,red,,\na.mp4,4,8,green,,", "overlapping"),
        ("a.mp4,0,5,red,g1,\na.mp4,5,8,green,g2,", "two groups"),
        ("a.mp4,0,5,red,,,", "too many"),
        ("", "no labels yet"),
    ],
)
def test_bad_labels(make_task, rows, message):
    with pytest.raises(UserError, match=message):
        load_labels(load_task(make_task(rows)))


def test_split_shares_and_stability():
    cfg = SplitConfig()
    first = assign([f"g{i}" for i in range(20)], {}, cfg)
    assert [list(first.values()).count(s) for s in ("train", "val", "test")] == [14, 3, 3]
    more = assign([f"g{i}" for i in range(40)], first, cfg)
    assert all(more[g] == s for g, s in first.items())
    assert [list(more.values()).count(s) for s in ("train", "val", "test")] == [28, 6, 6]


def test_split_file_edits_win(make_task):
    task = load_task(make_task("".join(f"{v}.mp4,0,5,red,,\n" for v in "abc")))
    videos = load_labels(task)
    load_splits(task, videos)
    task.splits_path.write_text("group,split\na.mp4,test\nold.mp4,val\n")
    assert load_splits(task, videos)["a.mp4"] == "test"
    assert "old.mp4,val" in task.splits_path.read_text()


def test_plan_is_dense_only_where_hard():
    video = VideoLabels(
        "v", "v", [Segment(0, 100, "a"), Segment(103, 200, "b"), Segment(200, 230, "b", ("blocked",))]
    )
    times = plan_times(video, SampleConfig(5, 1, 10, ["blocked"]))
    assert [t for t in times if t < 90] == list(range(0, 90, 5))
    assert [t for t in times if 90 <= t < 113] == [*range(90, 100), *range(103, 113)]
    assert [t for t in times if t >= 200] == list(range(200, 230))


def test_plan_keeps_short_segments():
    assert plan_times(VideoLabels("v", "v", [Segment(11, 12, "a")]), SampleConfig()) == [11]


def test_tracker_holds_and_ignores_unsure():
    tracker = Tracker(DecideConfig(hold_sec=2, hold_by_class={"c": 0}))
    seen = [(t, tracker.state) for t, a in enumerate(["a", "a", "a", "b", None, "b", "b", "b", "c"]) if tracker.update(t, a)]
    # The unsure answer at 4 restarts the wait for b.
    assert seen == [(2, "a"), (7, "b"), (8, "c")]


def test_answer_needs_the_threshold():
    assert answer([0.1, 0.9], ["a", "b"], 0.8) == "b"
    assert answer([0.3, 0.7], ["a", "b"], 0.8) is None


VIDEO = VideoLabels("v", "v", [Segment(0, 100, "a"), Segment(104, 200, "b"), Segment(300, 400, "b")])


def test_score_found_with_delay():
    s = score(VIDEO, [Change(3, None, "a"), Change(107, "a", "b")])
    assert (s.true_changes, s.delays, s.missed, s.false) == (1, [3], [], [])


def test_score_missed_false_and_unjudged():
    s = score(VIDEO, [Change(3, None, "a"), Change(50, "a", "b"), Change(60, "b", "a"), Change(250, "a", "b")])
    assert (len(s.missed), len(s.false), len(s.unjudged), s.delays) == (1, 1, 1, [])


def test_score_start_state_is_not_a_find():
    s = score(VIDEO, [Change(107, None, "b")])
    assert (len(s.missed), s.false, s.delays) == (1, [], [])
    assert len(score(VIDEO, [Change(3, None, "b")]).false) == 1


def test_reads_a_veilwatch_trace(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text("wall_time,t_sec,red_share,state,closed_votes\nx,0.0,1,UNKNOWN,3\nx,3.0,1,CLOSED,3\nx,9.0,0,OPEN,0\n")
    assert changes_of(read_trace(path, ["closed", "open"])) == [Change(3, None, "closed"), Change(9, "closed", "open")]
    with pytest.raises(UserError):
        read_trace(path, ["on", "off"])


def test_balanced_counts_classes_evenly():
    probs = torch.tensor([[0.9, 0.1]] * 9 + [[0.9, 0.1]])
    assert balanced(probs, torch.tensor([0] * 9 + [1]))[1] == pytest.approx(0.5)


def test_augment_keeps_shape_and_range():
    x = torch.rand(8, 3, 64, 64)
    before = x.clone()
    y = augment(x, AugmentConfig(flip=True), torch.Generator().manual_seed(1))
    assert y.shape == x.shape and y.min() >= 0 and y.max() <= 1
    assert torch.equal(x, before) and not torch.equal(x, y)
    still = AugmentConfig(0, 0, 0, 0)
    assert torch.equal(augment(x, still, torch.Generator()), x)


def test_flat_pictures_are_flat():
    x = flat_pictures(200, 32, torch.Generator().manual_seed(0))
    assert x.shape == (200, 3, 32, 32) and x.min() >= 0 and x.max() <= 1
    assert x.std(dim=(2, 3)).max() < 0.03
    level = x.mean(dim=(2, 3))
    assert level.min() < 0.02 and level.max() > 0.98
    assert 60 < int((level.std(dim=1) < 0.01).sum()) < 140  # about half are gray


def test_flat_class_must_exist(make_task):
    root = make_task(extra='[augment]\nflat_class = "blue"\n')
    with pytest.raises(UserError, match="flat_class"):
        load_task(root)


def test_small_model_is_small():
    assert parameter_count(build("small", 3)) < 500_000


def test_region_scales_with_the_frame():
    cfg = InputConfig([640, 90, 620, 700], [1920, 1080])
    assert region_in(cfg, 1920, 1080) == (640, 90, 620, 700)
    assert region_in(cfg, 1280, 720) == (426, 60, 414, 466)
    assert region_in(InputConfig(), 640, 360) == (0, 0, 640, 360)
    with pytest.raises(UserError, match="shape"):
        region_in(cfg, 1440, 1080)
