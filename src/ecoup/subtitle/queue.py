"""Subtitle queue & folder batch discovery helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

VIDEO_EXTENSIONS: tuple[str, ...] = (
    ".mp4",
    ".mkv",
    ".avi",
    ".mov",
    ".webm",
    ".m4v",
    ".ts",
    ".flv",
)


def is_subbed_video(path: str | Path) -> bool:
    """Return True if the filename stem already ends with ``_sub`` (case-insensitive)."""
    return Path(path).stem.lower().endswith("_sub")


def discover_videos_in_folder(
    folder: str | Path,
    *,
    recursive: bool = False,
    skip_subbed: bool = True,
) -> list[Path]:
    """Return sorted video paths inside *folder*.

    Skips files located inside hidden/work directories (e.g. ``.sub_work_*``)
    and, when *skip_subbed* is True, ignores videos whose stem already ends
    with ``_sub``.
    """
    root = Path(folder)
    if not root.exists():
        raise FileNotFoundError(f"Folder not found: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Not a directory: {root}")

    ext_set = set(VIDEO_EXTENSIONS)
    candidates: list[Path] = []
    iterator = root.rglob("*") if recursive else root.iterdir()
    for p in iterator:
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        if any(part.startswith(".") for part in rel.parent.parts):
            continue
        if p.suffix.lower() not in ext_set:
            continue
        if skip_subbed and is_subbed_video(p):
            continue
        candidates.append(p)

    candidates.sort(key=lambda p: p.relative_to(root).as_posix().lower())
    return candidates


def build_sub_output_path(
    input_video: str | Path,
    output_dir: Optional[str | Path] = None,
    *,
    base_input_dir: Optional[str | Path] = None,
    preserve_subdirs: bool = False,
) -> Path:
    """Build output video path ``<original_stem>_sub.mp4``.

    When *output_dir* is None or empty, saves alongside the original video.
    """
    inp = Path(input_video)
    out_filename = f"{inp.stem}_sub.mp4"

    if output_dir is not None and str(output_dir).strip():
        out_root = Path(str(output_dir).strip())
        if preserve_subdirs and base_input_dir is not None:
            try:
                rel_parent = inp.resolve().parent.relative_to(Path(base_input_dir).resolve())
                if rel_parent != Path("."):
                    target_dir = out_root / rel_parent
                else:
                    target_dir = out_root
            except ValueError:
                target_dir = out_root
        else:
            target_dir = out_root
    else:
        target_dir = inp.parent

    return target_dir / out_filename


@dataclass
class SubtitleQueueItem:
    """Represents a single queued video in the Subtitle tab."""

    item_id: int
    input_path: Path
    output_path: Path
    out_dir: Path
    base_input_dir: Optional[Path] = None
    preserve_subdirs: bool = False
    status: str = "pending"
    message: str = ""
    cues: int = 0
