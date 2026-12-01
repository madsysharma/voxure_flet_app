"""
results_view.py — renders an analysis result / journal entry.

Shared by the live and upload screens, the journal entry page and the home
page.  Older journal entries (``critique`` as a string or a list of
``{timestamp, critique}`` bubbles, optional ``summary``) are still rendered.
"""

from __future__ import annotations

import os
import subprocess
import sys
from typing import Any, Dict, List, Optional

import flet as ft

import knowledge_base as kb

from . import ui


def _pct(x: Optional[float]) -> str:
    return "—" if x is None else f"{round(x * 100)}"


def _title(entry: Dict[str, Any]) -> str:
    song = entry.get("song") or "Untitled performance"
    genre = entry.get("genre")
    return f"{song} · {genre}" if genre else song


def _score_tile(label: str, value: Optional[float]) -> ft.Container:
    return ft.Container(
        content=ft.Column(
            [
                ui.label(label),
                ft.Row(
                    [
                        ui.text(_pct(value), size=ui.SIZE_H1 + 4, weight=ft.FontWeight.BOLD,
                                color=ui.score_color(value) if value is not None else ui.TEXT_LIGHT),
                        ui.text("/100", size=ui.SIZE_SMALL, color=ui.TEXT_LIGHT),
                    ],
                    spacing=4,
                    vertical_alignment=ft.CrossAxisAlignment.END,
                ),
            ],
            spacing=4,
        ),
        padding=ft.Padding.symmetric(horizontal=20, vertical=14),
        bgcolor=ui.GRAY_BG,
        col={"xs": 12, "sm": 4},
    )


def legacy_critique_text(entry: Dict[str, Any]) -> str:
    raw = entry.get("critique", "")
    if isinstance(raw, list):
        return "\n\n".join(
            f"**{c.get('timestamp', '')}** {c.get('critique', '')}".strip() for c in raw if isinstance(c, dict)
        )
    return str(raw or "")


def preview(entry: Dict[str, Any], length: int = 110) -> str:
    text = entry.get("summary") or legacy_critique_text(entry)
    text = " ".join(line for line in text.splitlines() if not line.startswith("#")).replace("*", "").strip()
    return text[:length] + ("…" if len(text) > length else "")


def entry_summary(entry: Dict[str, Any]) -> ft.Column:
    """Compact card body: date, title, three scores, flagged posture issues."""
    scores = entry.get("scores") or {}
    detected = [
        kb.POSTURE_LABELS[k]
        for k, v in (entry.get("posture") or {}).get("issues", {}).items()
        if v.get("detected")
    ]
    rows: List[ft.Control] = [
        ft.Row(
            [ui.label(entry.get("date", "")), ui.label("Live" if entry.get("source") == "live" else "Upload" if entry.get("source") else "")],
            alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
        ),
        ui.text(_title(entry), size=ui.SIZE_H3, weight=ft.FontWeight.W_600, color=ui.NAVY),
    ]
    if scores:
        rows.append(
            ft.Row(
                [
                    ui.tag(f"Overall {_pct(scores.get('overall'))}"),
                    ui.tag(f"Vocal {_pct(scores.get('vocal'))}"),
                    ui.tag(f"Posture {_pct(scores.get('posture'))}"),
                ],
                wrap=True,
                spacing=8,
            )
        )
    if detected:
        rows.append(ui.text("Watch: " + ", ".join(d.lower() for d in detected), size=ui.SIZE_SMALL, color=ui.WARNING))
    elif not scores:
        rows.append(ui.text(preview(entry), size=ui.SIZE_SMALL, color=ui.TEXT_LIGHT))
    return ft.Column(rows, spacing=8)


def _open_file(path: str) -> None:
    try:
        if sys.platform.startswith("win"):
            os.startfile(path)  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])
    except Exception as exc:
        print(f"[results] could not open {path}: {exc}")


def _posture_section(posture: Dict[str, Any]) -> List[ft.Control]:
    out: List[ft.Control] = [ui.subheading("Posture, frame by frame")]
    if not posture.get("available"):
        out.append(ui.text(posture.get("reason", "Posture was not analysed."), color=ui.TEXT_LIGHT))
        return out
    out.append(
        ui.text(
            f"{posture['frames_with_person']} frames analysed · camera view: {posture['camera_view']}",
            size=ui.SIZE_SMALL,
            color=ui.TEXT_LIGHT,
        )
    )
    rows = []
    skipped = []
    for issue, v in posture["issues"].items():
        if not v.get("assessable"):
            skipped.append(kb.POSTURE_LABELS[issue].lower())
            continue
        ratio = v.get("frame_ratio") or 0.0
        when = ""
        if v.get("detected") and v.get("segments"):
            when = " · " + ", ".join(f"{a:.0f}–{b:.0f}s" for a, b in v["segments"][:3])
        rows.append(
            ft.Row(
                [
                    ft.Icon(
                        ft.Icons.WARNING_AMBER if v["detected"] else ft.Icons.CHECK_CIRCLE,
                        color=ui.WARNING if v["detected"] else ui.SUCCESS,
                        size=20,
                    ),
                    ft.Column(
                        [
                            ui.text(kb.POSTURE_LABELS[issue], weight=ft.FontWeight.W_500),
                            ui.text(
                                f"{round(ratio * 100)}% of frames{when}",
                                size=ui.SIZE_SMALL,
                                color=ui.TEXT_LIGHT,
                            ),
                            *(
                                [ui.text(kb.POSTURE_CUES[issue], size=ui.SIZE_SMALL, color=ui.NAVY)]
                                if v["detected"]
                                else []
                            ),
                        ],
                        spacing=2,
                        expand=True,
                    ),
                ],
                vertical_alignment=ft.CrossAxisAlignment.START,
            )
        )
    out += rows
    if skipped:
        hint = " Record side-on to check these." if posture.get("camera_view") == "front" else ""
        out.append(ui.text(f"Not assessable from this recording: {', '.join(skipped)}.{hint}",
                           size=ui.SIZE_SMALL, color=ui.TEXT_LIGHT, italic=True))
    return out


def _vocal_section(vocal: Dict[str, Any]) -> List[ft.Control]:
    out: List[ft.Control] = [ui.subheading("Vocal qualities")]
    if not vocal.get("available"):
        out.append(ui.text(vocal.get("reason", "The voice was not analysed."), color=ui.TEXT_LIGHT))
        return out
    for k in [*kb.VOCAL_QUALITIES, "strain"]:
        out.append(ui.score_bar(kb.QUALITY_LABELS[k], vocal["scores"].get(k)))
    trend = vocal.get("late_vs_early")
    if trend is not None and abs(trend) >= 0.05:
        out.append(
            ui.text(
                f"Tone quality {'rose' if trend > 0 else 'dipped'} by {abs(round(trend * 100))} points "
                "between the first and last third of the performance.",
                size=ui.SIZE_SMALL,
                color=ui.SUCCESS if trend > 0 else ui.WARNING,
            )
        )
    out.append(ui.text(f"Based on {vocal.get('windows', 0)} sung segments.", size=ui.SIZE_SMALL, color=ui.TEXT_LIGHT))
    return out


def build_results(entry: Dict[str, Any]) -> List[ft.Control]:
    """Full report for one session."""
    controls: List[ft.Control] = [
        ft.Column(
            [ui.label(entry.get("date", "")), ui.text(_title(entry), size=ui.SIZE_H2, weight=ft.FontWeight.W_600, color=ui.NAVY)],
            spacing=4,
        )
    ]
    scores = entry.get("scores")
    if scores:
        controls.append(
            ft.ResponsiveRow(
                [
                    _score_tile(
                        "Overall" if scores.get("vocal") is not None and scores.get("posture") is not None
                        else "Overall (posture only)" if scores.get("posture") is not None
                        else "Overall (voice only)",
                        scores.get("overall"),
                    ),
                    _score_tile("Vocal", scores.get("vocal")),
                    _score_tile("Posture", scores.get("posture")),
                ],
                spacing=12,
                run_spacing=12,
            )
        )
    if entry.get("progress_notes"):
        controls.append(
            ui.card(
                ft.Column(
                    [ui.label("Progress"), *[ui.text("• " + n, size=ui.SIZE_SMALL) for n in entry["progress_notes"]]],
                    spacing=6,
                ),
                padding=20,
                bgcolor=ft.Colors.with_opacity(0.35, ui.LIGHT_LAVENDER),
            )
        )

    if entry.get("vocal") or entry.get("posture"):
        controls.append(
            ft.ResponsiveRow(
                [
                    ft.Column(_vocal_section(entry.get("vocal") or {}), spacing=12, col={"xs": 12, "md": 6}),
                    ft.Column(_posture_section(entry.get("posture") or {}), spacing=12, col={"xs": 12, "md": 6}),
                ],
                spacing=32,
                run_spacing=24,
            )
        )

    critique = entry.get("critique")
    controls.append(ui.subheading("Your coaching"))
    if isinstance(critique, str) and critique.strip() and entry.get("critique_source"):
        controls.append(
            ft.Markdown(
                critique,
                selectable=True,
                extension_set=ft.MarkdownExtensionSet.GITHUB_WEB,
                md_style_sheet=ft.MarkdownStyleSheet(
                    h2_text_style=ui.text_style(ui.SIZE_H3, ft.FontWeight.W_600, ui.NAVY),
                    p_text_style=ui.text_style(ui.SIZE_BODY, color=ui.TEXT_PRIMARY),
                    list_bullet_text_style=ui.text_style(ui.SIZE_BODY, color=ui.TEXT_PRIMARY),
                ),
            )
        )
        source = entry["critique_source"]
        controls.append(
            ui.text(
                "Written by " + ("Voxure's rule-based coach (no language model available)" if source == "rule-based" else source),
                size=ui.SIZE_SMALL,
                color=ui.TEXT_LIGHT,
                italic=True,
            )
        )
    else:  # legacy entries
        if entry.get("summary"):
            controls.append(ui.text(entry["summary"]))
        controls.append(ft.Markdown(legacy_critique_text(entry) or "_No critique saved._", selectable=True))

    if entry.get("retrieved"):
        controls.append(
            ui.text(
                "Sources: " + "; ".join(f"{r['title']} ({r['source']})" for r in entry["retrieved"]),
                size=ui.SIZE_SMALL,
                color=ui.TEXT_LIGHT,
            )
        )

    media = {k: v for k, v in (entry.get("media") or {}).items() if v and os.path.exists(v)}
    if media:
        names = {"coaching": "Play coaching video/audio", "narration": "Play spoken feedback", "sung_demo": "Play sung demo"}
        controls.append(
            ft.Row(
                [ui.outline_button(names.get(k, k), lambda e, p=p: _open_file(p), icon=ft.Icons.PLAY_ARROW) for k, p in media.items()],
                wrap=True,
                spacing=12,
            )
        )
    if entry.get("warnings"):
        controls.append(
            ft.ExpansionTile(
                title=ui.text("Notes from the analysis", size=ui.SIZE_SMALL, color=ui.TEXT_LIGHT),
                controls=[ui.text("• " + w, size=ui.SIZE_SMALL, color=ui.TEXT_LIGHT) for w in entry["warnings"]],
            )
        )
    return controls


# ---------------------------------------------------------------------------
# Trends (journal)
# ---------------------------------------------------------------------------
def trend_chart(entries: List[Dict[str, Any]], key: str, label: str, max_points: int = 12) -> Optional[ft.Column]:
    """Mini bar chart of ``scores[key]`` (or ``vocal.scores[key]``) over sessions, oldest → newest."""
    points = []
    for e in reversed(entries):  # entries are newest first
        if key in ("overall", "vocal", "posture"):
            v = (e.get("scores") or {}).get(key)
        else:
            v = ((e.get("vocal") or {}).get("scores") or {}).get(key)
        if v is not None:
            points.append((e.get("date", "")[:10], float(v)))
    points = points[-max_points:]
    if len(points) < 2:
        return None
    bars = [
        ft.Container(
            width=18,
            height=max(4, 80 * v),
            bgcolor=ui.score_color(v),
            tooltip=f"{d}: {round(v * 100)}",
        )
        for d, v in points
    ]
    delta = points[-1][1] - points[0][1]
    return ft.Column(
        [
            ft.Row(
                [
                    ui.text(label, size=ui.SIZE_SMALL, weight=ft.FontWeight.W_500),
                    ui.text(f"{'+' if delta >= 0 else ''}{round(delta * 100)}", size=ui.SIZE_SMALL,
                            color=ui.SUCCESS if delta >= 0 else ui.WARNING),
                ],
                alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
            ),
            ft.Container(
                ft.Row(bars, spacing=4, vertical_alignment=ft.CrossAxisAlignment.END),
                height=84,
                alignment=ft.Alignment.BOTTOM_LEFT,
            ),
        ],
        spacing=6,
        col={"xs": 12, "sm": 6, "md": 4},
    )
