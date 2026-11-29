"""Self-contained HTML training report for the ResNet-18 moire detection baseline."""

from __future__ import annotations

import base64
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

from config import CLASS_NAMES, JSON_ENCODING

PAGE_TITLE: str = "Training report — Spatial-Moire-Effect-Detection"

REPORT_CSS: str = (
    "body { font-family: system-ui, 'Segoe UI', sans-serif; margin: 24px auto; max-width: 1080px; "
    "padding: 0 16px; color: #1b1b1b; background: #fafafa; line-height: 1.5; }\n"
    "h1 { font-size: 20px; margin-bottom: 4px; }\n"
    "h2 { font-size: 15px; margin: 28px 0 8px; border-bottom: 2px solid #2e7d32; padding-bottom: 4px; }\n"
    "h3 { font-size: 13px; margin: 14px 0 4px; }\n"
    "table { border-collapse: collapse; font-size: 12px; margin: 8px 0; }\n"
    "th, td { border: 1px solid #ccc; padding: 3px 8px; text-align: left; }\n"
    "th { background: #eeeeee; }\n"
    "td.num { text-align: right; font-variant-numeric: tabular-nums; }\n"
    "p.meta { font-size: 12px; color: #555; margin-bottom: 12px; }\n"
    "p.note { font-size: 12px; color: #777; }\n"
    "ul { font-size: 12px; color: #333; margin: 8px 0; padding-left: 22px; }\n"
    "li { margin: 3px 0; }\n"
    "img { max-width: 100%; height: auto; border: 1px solid #ddd; background: #ffffff; display: block; }\n"
    "div.figure { margin: 14px 0; }\n"
    "div.caption { font-size: 11px; color: #333; margin-top: 3px; }\n"
    "footer { font-size: 12px; color: #555; margin-top: 36px; border-top: 1px solid #ccc; padding-top: 10px; }\n"
    "code { background: #eeeeee; padding: 1px 5px; border-radius: 3px; font-size: 11px; word-break: break-all; }\n"
)

HISTORY_COLUMNS: tuple[tuple[str, str], ...] = (
    ("epoch", "epoch"),
    ("train_loss", "train loss"),
    ("train_accuracy", "train accuracy"),
    ("val_loss", "val loss"),
    ("val_accuracy", "val accuracy"),
    ("val_f1", "val F1"),
    ("learning_rate", "learning rate"),
)

TEST_METRIC_LABELS: tuple[tuple[str, str], ...] = (
    ("patch_threshold", "patch decision threshold (window is moire at p >= threshold)"),
    ("patch_num_samples", "windows (patches) evaluated"),
    ("patch_loss", "patch loss (mean BCE per window)"),
    ("patch_accuracy", "patch accuracy"),
    ("patch_precision", "patch precision"),
    ("patch_recall", "patch recall"),
    ("patch_f1", "patch F1"),
    ("patch_roc_auc", "patch ROC-AUC"),
    ("image_count_threshold", "image criterion threshold (image is moire when more than N windows are moire)"),
    ("image_probability_threshold", "image criterion per-window probability threshold"),
    ("image_num_samples", "images evaluated"),
    ("image_num_patches", "windows covered by the image pass"),
    ("image_patches_per_image", "windows per image"),
    ("image_accuracy", "image accuracy"),
    ("image_precision", "image precision"),
    ("image_recall", "image recall"),
    ("image_f1", "image F1"),
    ("image_mean_moire_windows_clean", "mean moire windows per clean image"),
    ("image_mean_moire_windows_moire", "mean moire windows per moire image"),
    ("checkpoint_epoch", "checkpoint epoch"),
)


def _format_cell(value: Any, key: str | None = None) -> str:
    if value is None:
        return '<td class="num">—</td>'
    if isinstance(value, bool):
        return f"<td>{'yes' if value else 'no'}</td>"
    if key == "learning_rate" and isinstance(value, float):
        return f'<td class="num">{value:.2e}</td>'
    if isinstance(value, float):
        return '<td class="num">—</td>' if value != value else f'<td class="num">{value:.4f}</td>'
    if isinstance(value, int):
        return f'<td class="num">{value}</td>'
    return f"<td>{escape(str(value))}</td>"


def _table_html(headers: list[str], rows: list[list[str]]) -> str:
    head = "<tr>" + "".join(f"<th>{escape(header)}</th>" for header in headers) + "</tr>"
    body = "".join("<tr>" + "".join(row) + "</tr>" for row in rows)
    return f"<table>{head}{body}</table>"


def _settings_rows(run_settings: list[tuple[str, Any]]) -> list[list[str]]:
    return [
        [f"<td>{escape(str(label))}</td>", _format_cell(value=value)]
        for label, value in (run_settings or [])
    ]


def _history_rows(history: dict) -> list[list[str]]:
    rows: list[list[str]] = []
    for position in range(len(history.get("epoch") or [])):
        cells: list[str] = []
        for key, _label in HISTORY_COLUMNS:
            values = history.get(key) or []
            value = values[position] if position < len(values) else None
            cells.append(_format_cell(value=value, key=key))
        rows.append(cells)
    return rows


def _metrics_rows(test_metrics: dict) -> list[list[str]]:
    rows: list[list[str]] = []
    handled = (
        {key for key, _label in TEST_METRIC_LABELS}
        | {"confusion_matrix", "counts", "patch_confusion_matrix", "patch_counts", "image_confusion_matrix", "image_counts"}
    )
    for key, label in TEST_METRIC_LABELS:
        if key in test_metrics:
            rows.append([f"<td>{escape(label)}</td>", _format_cell(value=test_metrics[key])])
    for key, value in test_metrics.items():
        if key in handled:
            continue
        rows.append([f"<td>{escape(key.replace('_', ' '))}</td>", _format_cell(value=value)])
    return rows


def _confusion_matrix_html(confusion: Any) -> str:
    if not isinstance(confusion, dict) or not confusion.get("matrix"):
        return ""
    matrix = confusion["matrix"]
    names = [escape(str(name)) for name in CLASS_NAMES]
    head = "<tr><th>actual \\ predicted</th>" + "".join(f"<th>{name}</th>" for name in names) + "</tr>"
    rows = "".join(
        "<tr><th>" + names[row_index] + "</th>"
        + "".join(_format_cell(value=matrix[row_index][column]) for column in range(len(names)))
        + "</tr>"
        for row_index in range(len(names))
    )
    return f"<table>{head}{rows}</table>"


def _figure_html(caption: str, path: Path) -> str:
    if not path.is_file():
        return (
            f'<div class="figure"><div class="caption">{escape(caption)} — '
            f'<span class="note">not written (missing {escape(path.name)})</span></div></div>'
        )
    data_uri = "data:image/png;base64," + base64.b64encode(s=path.read_bytes()).decode(encoding="ascii")
    return (
        f'<div class="figure"><img src="{data_uri}" alt="{escape(caption)}">'
        f'<div class="caption">{escape(caption)} · <code>{escape(path.name)}</code></div></div>'
    )


def write_training_report(
    output_path: Path,
    history: dict,
    run_settings: list[tuple[str, Any]] | None = None,
    test_metrics: dict | None = None,
    images: list[tuple[str, Path]] | None = None,
    notes: list[str] | None = None,
) -> None:
    """Write the self-contained HTML report of one train_baseline.py run.

    Sections: run settings, the per-epoch history table, the best checkpoint,
    the held-out test evaluation split into the patch-level section
    (evaluate_patches rows plus the per-window confusion matrix) and the
    image-level section (evaluate_images rows plus the whole-image
    confusion matrix) when test_metrics carries them (when the test stage
    ran) and the run's PNG artifacts — the training curves and both
    confusion matrices — embedded as base64 data URIs, so the single file
    renders offline with no external resources. history is run_training's
    return dict (best_val_f1 / best_epoch included), test_metrics the merged
    evaluate_patches / evaluate_images output plus the extra keys
    train_baseline.py adds, images a list of (caption, path) pairs and notes
    free-text lines rendered as a closing notes section.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sections: list[str] = []
    sections.append(f"<h1>{PAGE_TITLE}</h1>")
    sections.append(
        '<p class="meta">generated ' + escape(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        + " · self-contained HTML — plots embedded as base64, no external resources</p>"
    )
    if run_settings:
        sections.append("<h2>Run settings</h2>")
        sections.append(_table_html(headers=["setting", "value"], rows=_settings_rows(run_settings=run_settings)))
    sections.append("<h2>Per-epoch history</h2>")
    sections.append(
        _table_html(
            headers=[label for _key, label in HISTORY_COLUMNS],
            rows=_history_rows(history=history),
        )
    )
    sections.append("<h2>Best checkpoint</h2>")
    sections.append(
        _table_html(
            headers=["quantity", "value"],
            rows=[
                ["<td>best epoch</td>", _format_cell(value=history.get("best_epoch"))],
                ["<td>best val F1</td>", _format_cell(value=history.get("best_val_f1"))],
            ],
        )
    )
    if test_metrics:
        sections.append("<h2>Held-out test evaluation — patch level (evaluate_patches)</h2>")
        patch_level_metrics = {
            key: value
            for key, value in test_metrics.items()
            if key.startswith("patch_") or key == "checkpoint_epoch"
        }
        if patch_level_metrics:
            sections.append(_table_html(headers=["metric", "value"], rows=_metrics_rows(test_metrics=patch_level_metrics)))
        patch_confusion_html = _confusion_matrix_html(confusion=test_metrics.get("patch_confusion_matrix"))
        if patch_confusion_html:
            sections.append("<h3>Confusion matrix (per window, probability threshold)</h3>")
            sections.append(patch_confusion_html)
        sections.append("<h2>Held-out test evaluation — image level (evaluate_images)</h2>")
        image_level_metrics = {key: value for key, value in test_metrics.items() if key.startswith("image_")}
        if image_level_metrics:
            sections.append(_table_html(headers=["metric", "value"], rows=_metrics_rows(test_metrics=image_level_metrics)))
        else:
            sections.append('<p class="note">image-level metrics not written — evaluate_images output missing</p>')
        image_confusion_html = _confusion_matrix_html(confusion=test_metrics.get("image_confusion_matrix"))
        if image_confusion_html:
            count_threshold = test_metrics.get("image_count_threshold")
            heading = "Confusion matrix (whole image, sliding-window criterion)"
            if count_threshold is not None:
                heading += f" — image is moire when more than {count_threshold} windows are moire"
            sections.append(f"<h3>{escape(heading)}</h3>")
            sections.append(image_confusion_html)
    else:
        sections.append('<p class="note">test evaluation skipped — no test source folders configured</p>')
    if images:
        sections.append("<h2>Artifacts</h2>")
        for caption, path in images:
            sections.append(_figure_html(caption=caption, path=path))
    if notes:
        sections.append("<h2>Notes</h2>")
        sections.append("<ul>" + "".join(f"<li>{escape(note)}</li>" for note in notes) + "</ul>")
    html = (
        '<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n<title>'
        + escape(PAGE_TITLE)
        + f"</title>\n<style>{REPORT_CSS}</style>\n</head>\n<body>\n"
        + "\n".join(sections)
        + "\n<footer>written by <code>write_training_report</code> "
        "(src/spatial_moire/baseline/report.py) — regenerate by rerunning <code>train_baseline.py</code>"
        "</footer>\n</body>\n</html>\n"
    )
    output_path.write_text(data=html, encoding=JSON_ENCODING)
