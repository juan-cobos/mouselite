"""Fine-tune an rfdetr model on a COCO dataset. Needs `pip install mouselite[train]`."""

import os
import signal
import sys
from datetime import datetime
from pathlib import Path

from mouselite.models import BASE, MOUSELITE, build_model
from mouselite.runs import OUTPUT_DIR, save_run, write_run_info


def default_output_dir() -> Path:
    """`output/<timestamp>`, so each run gets its own folder."""
    return OUTPUT_DIR / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def train(
    dataset_path: str | Path,
    kind: str,
    size: str = "medium",
    weights: str | Path = BASE,
    output_dir: str | Path | None = None,
    epochs: int = 10,
    batch_size: int = 4,
    from_format: str | None = None,
    symlink: bool = True,
    **kwargs,
) -> Path:
    """Fine-tune a model and return the folder holding its checkpoints.

    Args:
        dataset_path: The dataset to train on. Without `from_format`, a folder in the
            layout rfdetr expects (`train/` and `valid/`, each with its images and
            `_annotations.coco.json`). With `from_format`, the project to convert first:
            for `"deeplabcut"` its folder or its `config.yaml`, for `"lightning-pose"`
            its folder or one of its label CSVs (`CollectedData*.csv`).
        kind: `"detection"`, `"segmentation"` or `"keypoints"`.
        size: `"nano"`, `"small"`, `"medium"` or `"large"`. Ignored for keypoints,
            which has a single size.
        weights: Where training starts from: `BASE` (rfdetr's pretrained weights),
            `MOUSELITE` (the released mouselite weights) or a checkpoint path.
        output_dir: Where the checkpoints, logs and converted dataset go. Defaults to
            `default_output_dir()`.
        epochs: Number of training epochs.
        batch_size: Images per step.
        from_format: The format to convert `dataset_path` from, a key of
            `mouselite.format.FORMATS`. `None` if it is already in rfdetr's layout.
            Not supported for segmentation.
        symlink: When converting, symlink the images into the converted dataset
            instead of copying them.
        **kwargs: Forwarded to rfdetr's `train` (e.g. `lr`, `resolution`, `device`).
    """
    import matplotlib.pyplot as plt
    from rfdetr.visualize import plot_metrics

    from mouselite.format import prepare_dataset

    output_dir = Path(output_dir) if output_dir is not None else default_output_dir()
    dataset = prepare_dataset(dataset_path, output_dir, kind, from_format, symlink=symlink)
    if from_format is not None:
        print(f"converted {from_format} dataset to {dataset}")
    output_dir.mkdir(parents=True, exist_ok=True)
    info = {
        "kind": kind,
        "size": None if kind == "keypoints" else size,  # keypoints has a single size
        "weights": weights if weights in (BASE, MOUSELITE) else Path(weights).resolve(),
        "dataset_path": Path(dataset_path).resolve(),
        "from_format": from_format,
        "epochs": epochs,
        "batch_size": batch_size,
        "train_kwargs": kwargs,
        "status": "running",
        "started": _now(),
        "finished": None,
    }
    write_run_info(output_dir, info)

    try:
        model = build_model(kind, size, weights=weights)
        model.train(
            dataset_dir=str(dataset),
            output_dir=str(output_dir),
            epochs=epochs,
            batch_size=batch_size,
            **kwargs,
        )
    except BaseException as exc:
        # Lightning turns Ctrl-C into sys.exit(1) after shutting down gracefully
        interrupted = isinstance(exc, KeyboardInterrupt | SystemExit)
        info["status"] = "interrupted" if interrupted else "failed"
        info["finished"] = _now()
        write_run_info(output_dir, info)
        raise

    info["status"], info["finished"] = "finished", _now()
    write_run_info(output_dir, info)
    save_run(output_dir)
    figure = plot_metrics(
        str(output_dir / "metrics.csv"),
        output_path=str(output_dir / "metrics.png"),
    )
    # Only save it: left open, notebooks would draw the full-size figure under the cell
    plt.close(figure)
    return output_dir


def train_logged(log_path: str, kwargs: dict) -> None:
    """Train in a session of its own, printing to the log; the app's process target."""
    os.setsid()  # its own process group, so it can be stopped along with its workers
    # SIGINT stops it, even when the app was started with SIGINT ignored (e.g. nohup)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    os.environ.setdefault("COLUMNS", "120")  # rich's width when not printing to a terminal
    with open(log_path, "w") as log:
        for stream in (sys.stdout, sys.stderr):
            os.dup2(log.fileno(), stream.fileno())
            stream.reconfigure(line_buffering=True)
        train(**kwargs)
