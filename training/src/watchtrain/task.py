"""A task: what to look at, what the answers can be, and how to train for it."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

from .errors import UserError


@dataclass
class DataConfig:
    videos: str = "videos"
    labels: str = "labels.csv"


@dataclass
class InputConfig:
    region: list[int] | None = None  # x, y, width, height. None is the whole frame.
    frame_size: list[int] | None = None  # the frame the region was measured on
    size: int = 128  # the crop is scaled to size x size


@dataclass
class SampleConfig:
    every_sec: float = 5.0
    dense_every_sec: float = 1.0
    dense_window_sec: float = 15.0  # this close to a change, sample densely
    dense_tags: list[str] = field(default_factory=list)  # so are segments with these tags


@dataclass
class SplitConfig:
    train: float = 0.70
    val: float = 0.15
    test: float = 0.15
    seed: int = 0


@dataclass
class TrainConfig:
    arch: str = "small"
    epochs: int = 30
    patience: int = 8  # stop after this many epochs with no gain
    batch: int = 64
    lr: float = 0.001
    seed: int = 0


@dataclass
class AugmentConfig:
    brightness: float = 0.3
    color: float = 0.1
    shift: float = 0.08  # share of the image
    blocks: int = 2  # up to this many pasted over each image
    block_size: float = 0.5  # largest side, as a share of the image
    flip: bool = False  # only when left and right mean the same
    flat_class: str = ""  # train on drawn flat-color pictures with this label. Empty for none.
    flat_share: float = 0.1  # this many of them, as a share of the real pictures


@dataclass
class DecideConfig:
    sample_fps: float = 1.0
    threshold: float = 0.8  # below this the model takes no side
    hold_sec: float = 3.0
    hold_by_class: dict[str, float] = field(default_factory=dict)

    def hold(self, label: str) -> float:
        return self.hold_by_class.get(label, self.hold_sec)


SECTIONS = {
    "data": DataConfig,
    "input": InputConfig,
    "sample": SampleConfig,
    "split": SplitConfig,
    "train": TrainConfig,
    "augment": AugmentConfig,
    "decide": DecideConfig,
}


@dataclass
class Task:
    root: Path
    name: str
    classes: list[str]
    data: DataConfig
    input: InputConfig
    sample: SampleConfig
    split: SplitConfig
    train: TrainConfig
    augment: AugmentConfig
    decide: DecideConfig

    @property
    def labels_path(self) -> Path:
        return self.root / self.data.labels

    @property
    def splits_path(self) -> Path:
        return self.root / "splits.csv"

    @property
    def frames_dir(self) -> Path:
        return self.root / "frames"

    @property
    def runs_dir(self) -> Path:
        return self.root / "runs"

    def video_path(self, video: str) -> Path:
        return self.root / self.data.videos / video


def _same_type(value, default) -> bool:
    if isinstance(default, bool) or isinstance(value, bool):
        return isinstance(default, bool) and isinstance(value, bool)
    if isinstance(default, float):
        return isinstance(value, (int, float))
    return default is None or isinstance(value, type(default))


def make_section(name: str, raw: dict):
    cls = SECTIONS[name]
    if not isinstance(raw, dict):
        raise UserError(f"[{name}] must be a section")
    known = {f.name for f in fields(cls)}
    if unknown := set(raw) - known:
        raise UserError(f"[{name}] unknown key: {', '.join(sorted(unknown))}")
    default = cls()
    for key, value in raw.items():
        if not _same_type(value, getattr(default, key)):
            raise UserError(f"[{name}] {key} has the wrong type: {value!r}")
    return cls(**raw)


def _need(ok: bool, message: str) -> None:
    if not ok:
        raise UserError(message)


def _int_list(value, count: int) -> bool:
    return (
        isinstance(value, list)
        and len(value) == count
        and all(isinstance(v, int) and not isinstance(v, bool) for v in value)
    )


def _validate(t: Task) -> None:
    _need(
        isinstance(t.classes, list) and all(isinstance(c, str) and c.strip() == c and c for c in t.classes),
        "classes must be a list of names",
    )
    _need(len(t.classes) >= 2, "classes needs at least two names")
    folded = [c.lower() for c in t.classes]
    _need(len(set(folded)) == len(folded), "classes has a name twice")
    _need("unknown" not in folded, 'the class name "unknown" is reserved')

    i = t.input
    _need(32 <= i.size <= 1024, "[input] size must be 32 to 1024")
    if i.region is not None:
        _need(_int_list(i.region, 4), "[input] region must be x, y, width, height")
        _need(_int_list(i.frame_size, 2), "[input] region needs frame_size = [width, height]")
        x, y, w, h = i.region
        fw, fh = i.frame_size
        _need(
            x >= 0 and y >= 0 and w > 0 and h > 0 and x + w <= fw and y + h <= fh,
            "[input] region is outside frame_size",
        )
    elif i.frame_size is not None:
        _need(_int_list(i.frame_size, 2), "[input] frame_size must be width, height")

    s = t.sample
    _need(s.every_sec > 0 and s.dense_every_sec > 0, "[sample] intervals must be above 0")
    _need(s.dense_window_sec >= 0, "[sample] dense_window_sec cannot be negative")
    p = t.split
    _need(p.train > 0 and p.val > 0 and p.test >= 0, "[split] train and val must be above 0")
    _need(abs(p.train + p.val + p.test - 1) < 1e-6, "[split] train, val and test must add up to 1")
    r = t.train
    _need(r.epochs > 0 and r.batch > 1 and r.lr > 0 and r.patience > 0, "[train] values must be above 0")
    a = t.augment
    _need(
        all(0 <= v < 1 for v in (a.brightness, a.color, a.shift)) and 0 < a.block_size <= 1 and a.blocks >= 0,
        "[augment] values are out of range",
    )
    _need(0 < a.flat_share <= 1, "[augment] flat_share must be above 0, up to 1")
    _need(a.flat_class in ("", *t.classes), f"[augment] flat_class is an unknown class: {a.flat_class}")
    d = t.decide
    _need(d.sample_fps > 0, "[decide] sample_fps must be above 0")
    # At one half or less, two classes could both pass.
    _need(0.5 < d.threshold <= 1, "[decide] threshold must be above 0.5, up to 1")
    for label, hold in d.hold_by_class.items():
        _need(label in t.classes, f"[decide] hold_by_class has an unknown class: {label}")
        _need(isinstance(hold, (int, float)) and hold >= 0, "[decide] hold times cannot be negative")
    _need(d.hold_sec >= 0, "[decide] hold times cannot be negative")


def load_task(folder: str | Path) -> Task:
    root = Path(folder)
    path = root / "task.toml"
    if not path.is_file():
        raise UserError(f"no task.toml in {root}. Start one with: watchtrain init {root}")
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as e:
        raise UserError(f"{path}: {e}") from None
    if unknown := set(raw) - set(SECTIONS) - {"name", "classes"}:
        raise UserError(f"{path}: unknown key: {', '.join(sorted(unknown))}")
    try:
        task = Task(
            root=root,
            name=str(raw.get("name", root.resolve().name)),
            classes=raw.get("classes", []),
            **{name: make_section(name, raw.get(name, {})) for name in SECTIONS},
        )
        _validate(task)
    except UserError as e:
        raise UserError(f"{path}: {e}") from None
    return task


TEMPLATE = """\
name = "{name}"

# The possible answers. Two or more. labels.csv uses these names.
classes = [{classes}]

[data]
videos = "videos"      # folder with the recordings, from this file
labels = "labels.csv"

[input]
# The part of the frame that matters, plus a margin: x, y, width, height.
# Leave both out to use the whole frame.
# region = [700, 100, 560, 400]
# frame_size = [1920, 1080]
size = 128             # the crop is scaled to size x size

[sample]
every_sec = 5
dense_every_sec = 1    # used near a change, and in segments with a dense tag
dense_window_sec = 15
dense_tags = []        # for example ["blocked"]

[split]                # by group (one recording session), never by frame
train = 0.70
val = 0.15
test = 0.15

[train]
arch = "small"         # or "mobilenet_v3_small", pre-trained
epochs = 30
patience = 8

[augment]
brightness = 0.3
color = 0.1
shift = 0.08
blocks = 2             # random blocks, to imitate people in the way
flip = false           # true only if a mirrored picture means the same
# flat_class = "other" # the answer for a picture of one flat color, as when the signal is lost

[decide]
sample_fps = 1
threshold = 0.8        # below this the model takes no side
hold_sec = 3           # an answer must hold this long before the state changes
# hold_by_class = {{ {first} = 5 }}
"""


def init_task(folder: str | Path, classes: list[str]) -> Path:
    root = Path(folder)
    if (root / "task.toml").exists() or (root / "labels.csv").exists():
        raise UserError(f"{root} already holds a task")
    bad = [c for c in classes if not c or not c.replace("_", "").replace("-", "").isalnum() or not c.isascii()]
    if bad or len({c.lower() for c in classes}) != len(classes) or len(classes) < 2:
        raise UserError("give two or more different class names, made of letters, digits, - and _")
    (root / "videos").mkdir(parents=True, exist_ok=True)
    (root / "task.toml").write_text(
        TEMPLATE.format(
            name=root.resolve().name.replace("\\", "").replace('"', ""),
            classes=", ".join(f'"{c}"' for c in classes),
            first=classes[0],
        ),
        encoding="utf-8",
    )
    (root / "labels.csv").write_text("video,start_sec,end_sec,label,group,tags\n", encoding="utf-8")
    load_task(root)
    return root
