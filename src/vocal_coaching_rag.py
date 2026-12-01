"""
vocal_coaching_rag.py — Voxure's analysis + RAG coaching pipeline.

    video ─┬─ audio ─► windowed MFCC + scattering ─► MultiLabelAudioRegressor
           │                                         (breath control, agility,
           │                                          phonation, resonance,
           │                                          stamina, strain)
           └─ frames ─► BlazePose landmarks (MediaPipe) ─► posture rules +
                                                        PostureMLP, per frame
    analysis + profile + history ─► retrieve coaching knowledge (built-in
    corpus + cached blog articles) ─► Llama critique (rule-based fallback)
    ─► optional Dia narration / DiffSinger demo / Deforum posture video

Main entry point: ``analyze_performance()``.  ``generate_rag_critique()`` and
``invoke_critique()`` are kept as thin wrappers for older callers.

Fixes vs. the previous version (see the patch notes for the full list):
  * the UI's ``from ..vocal_coaching_rag import`` was an invalid relative
    import, so every critique failed;
  * the uploaded video was never analysed (empty posture / vocal descriptions);
  * the audio model was built but its trained weights were never loaded;
  * the posture model was built with 66 inputs but the checkpoint has 99;
  * pose extraction looked for videos in an empty folder;
  * the audio model only ever heard the first ~2 s; it now scores windows
    across the whole performance (same features it was trained on);
  * "retrieval" always used the first scraped article; it now ranks a
    built-in corpus plus cached blog articles against the detected issues;
  * an 8B *base* (non-chat) Llama was re-loaded on every call; the model is
    now an instruct model, cached, configurable, with a rule-based fallback;
  * results went to performances.json in the working directory and never
    reached the journal; the caller now stores them per user;
  * MoviePy 2.x API (``subclipped``), Dia import/speaker tags, subprocess
    calls without shell quoting problems, outputs in a per-session folder.

Configuration (environment variables):
  VOXURE_LLM              "auto" (default) | "off"
  VOXURE_LLM_MODEL        Hugging Face model id (default: Llama 3.2 Instruct,
                          3B on GPU / 1B on CPU; gated — run `hf auth login`)
  VOXURE_LLM_GGUF         path to a GGUF file to run with llama-cpp-python
  VOXURE_SCRAPE_BLOGS     "1" (default) to refresh blog articles weekly, "0" off
  VOXURE_DIA_MODEL        Dia checkpoint (default nari-labs/Dia-1.6B-0626)
  VOXURE_DIFFSINGER_DIR   DiffSinger checkout (default ../DiffSinger)
  VOXURE_DEFORUM_SCRIPT   optional Deforum script for a posture demo video
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

import knowledge_base as kb

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)

AUDIO_MODEL_WEIGHTS = os.path.join(current_dir, "best_multilabel_audio_model.pth")
POSTURE_MODEL_WEIGHT = os.path.join(current_dir, "best_posture_estimator_model.pth")
BLAZEPOSE_MODEL_WEIGHTS = os.path.join(current_dir, "blazepose_mpii.pth")  # detector, training only

BLOG_SITES = [
    {"name": "Gemma Milburn", "url": "https://www.gemmamilburn.com/blog",
     "article_selector": "div.BlogList-item-content, article"},
    {"name": "30 Day Singer", "url": "https://www.30daysinger.com/blog",
     "article_selector": "div.blog-post-preview, div.blog-post, article"},
    {"name": "My Voice Coach", "url": "https://myvoicecoach.com/",
     "article_selector": "article, div.post, div.entry-content"},
    {"name": "The Naked Vocalist", "url": "https://www.thenakedvocalist.com/blog/",
     "article_selector": "div.post, article, div.entry-content"},
]
SCRAPE_TTL_SECONDS = 7 * 24 * 3600

ProgressFn = Callable[[float, str], None]


class Cancelled(Exception):
    pass


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------
def _data_dir() -> str:
    try:
        from app import data_manager

        return data_manager.data_dir()
    except Exception:
        path = os.path.join(current_dir, "storage", "data")
        os.makedirs(path, exist_ok=True)
        return path


def _ffmpeg() -> Optional[str]:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")


def _clip01(x: float) -> float:
    return float(min(1.0, max(0.0, x)))


def _mean(xs: Sequence[float]) -> Optional[float]:
    xs = [x for x in xs if x is not None]
    return float(sum(xs) / len(xs)) if xs else None


# ---------------------------------------------------------------------------
# Cached heavy resources
# ---------------------------------------------------------------------------
_cache: Dict[str, Any] = {}
_cache_lock = threading.Lock()


def _cached(key: str, factory: Callable[[], Any]) -> Any:
    with _cache_lock:
        if key not in _cache:
            _cache[key] = factory()
        return _cache[key]


# ---------------------------------------------------------------------------
# 1. Audio
# ---------------------------------------------------------------------------
def extract_audio(video_path: str, out_wav: str, sr: int = 24000) -> Optional[str]:
    """Mono WAV at ``sr``; returns None when the video has no audio track."""
    exe = _ffmpeg()
    if exe:
        proc = subprocess.run(
            [exe, "-y", "-loglevel", "error", "-i", video_path, "-vn", "-ac", "1", "-ar", str(sr), out_wav],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0 and os.path.exists(out_wav) and os.path.getsize(out_wav) > 1000:
            return out_wav
        if "does not contain any stream" in proc.stderr or "matches no streams" in proc.stderr:
            return None
    try:  # MoviePy fallback
        from moviepy import VideoFileClip

        with VideoFileClip(video_path) as clip:
            if clip.audio is None:
                return None
            clip.audio.write_audiofile(out_wav, fps=sr, nbytes=2, ffmpeg_params=["-ac", "1"], logger=None)
        return out_wav
    except Exception as exc:
        raise RuntimeError(f"Could not extract audio: {exc}") from exc


def analyze_voice(audio_path: str, progress: Optional[Callable[[float], None]] = None) -> Dict[str, Any]:
    import torch

    import models

    model = _cached("audio_model", lambda: models.load_audio_model(AUDIO_MODEL_WEIGHTS))
    extractor = _cached("audio_features", models.AudioFeatureExtractor)
    windows, times = extractor.windows_from_file(audio_path)
    if not windows:
        return {"available": False, "reason": "No singing was detected in the audio track."}
    feats = []
    for i, w in enumerate(windows):
        feats.append(extractor.features(w))
        if progress:
            progress((i + 1) / len(windows))
    with torch.no_grad():
        raw = model(torch.tensor(np.stack(feats), dtype=torch.float32)).cpu().numpy()
    strain_idx = kb.AUDIO_HEADS.index("strain")
    strain_grbas = raw[:, strain_idx].copy()
    scores_arr = np.clip(raw, 0.0, 1.0)
    # The strain head predicts a GRBAS rating (0 = normal … 3 = severe).  Report
    # it as 0–1 "vocal ease" so that, like the other qualities, higher is better.
    scores_arr[:, strain_idx] = models.strain_to_ease(strain_grbas)
    per_window = [dict(zip(kb.AUDIO_HEADS, map(float, row))) for row in scores_arr]
    scores = {k: float(np.mean([w[k] for w in per_window])) for k in kb.AUDIO_HEADS}

    trend = None
    if len(per_window) >= 6:
        third = len(per_window) // 3
        overall = [np.mean(list(w.values())) for w in per_window]
        trend = float(np.mean(overall[-third:]) - np.mean(overall[:third]))
    return {
        "available": True,
        "scores": scores,
        "strain_grbas": round(float(np.clip(strain_grbas.mean(), 0, 3)), 2),
        "windows": len(per_window),
        "window_times": [round(t, 1) for t in times],
        "late_vs_early": trend,
    }


# ---------------------------------------------------------------------------
# 2. Posture
# ---------------------------------------------------------------------------
def _segments(times: List[float], flags: List[bool], gap: float = 1.5) -> List[Tuple[float, float]]:
    segs: List[List[float]] = []
    for t, f in zip(times, flags):
        if not f:
            continue
        if segs and t - segs[-1][1] <= gap:
            segs[-1][1] = t
        else:
            segs.append([t, t])
    return [(round(a, 1), round(b, 1)) for a, b in segs if b - a >= 1.0 or len(segs) == 1]


def analyze_posture_video(video_path: str, progress: Optional[Callable[[float], None]] = None,
                          cancelled: Optional[Callable[[], bool]] = None) -> Dict[str, Any]:
    import pose_analysis

    res = pose_analysis.analyze_video_posture(video_path, progress=progress, cancelled=cancelled)
    frames = res["frames"]
    if not frames:
        return {
            "available": False,
            "reason": "No singer was visible in the video. Make sure your whole upper body is in frame.",
            "frames_analyzed": res["sampled"],
        }

    # The bundled PostureMLP is kept for transparency (stored as
    # ``model_probability``) but does not drive detections: it was trained on
    # BlazePose-detector outputs with the old, buggy labels and returns the same
    # flags for every pose.  Retrain it with models.train_posture_classifier
    # on MediaPipe landmarks to make it useful again.
    model_probs: Optional[np.ndarray] = None
    try:
        import torch

        import models

        mlp = _cached("posture_model", lambda: models.load_posture_model(POSTURE_MODEL_WEIGHT))
        with torch.no_grad():
            x = torch.tensor(res["poses"].reshape(len(frames), -1), dtype=torch.float32)
            model_probs = torch.sigmoid(mlp(x)).cpu().numpy()
    except Exception as exc:
        print(f"[posture] classifier unavailable: {exc}")

    issues: Dict[str, Any] = {}
    min_frames = max(3, int(0.2 * len(frames)))
    for j, issue in enumerate(kb.POSTURE_ISSUES):
        judged = [(f["t"], f["issues"][issue]) for f in frames if f["issues"][issue] is not None]
        flagged = [t for t, v in judged if v]
        ratio = len(flagged) / len(judged) if judged else None
        assessable = len(judged) >= min_frames
        issues[issue] = {
            "assessable": assessable,
            "frame_ratio": round(ratio, 3) if ratio is not None else None,
            "detected": bool(assessable and ratio is not None and ratio >= 0.3),
            "model_probability": round(float(model_probs[:, j].mean()), 3) if model_probs is not None else None,
            "segments": _segments([t for t, _ in judged], [v for _, v in judged]) if assessable else [],
        }
    ratios = [v["frame_ratio"] for v in issues.values() if v["assessable"]]
    views = res["views"]
    side_share = views.get("side", 0) / max(1, len(frames))
    return {
        "available": True,
        "frames_analyzed": res["sampled"],
        "frames_with_person": len(frames),
        "duration": res["duration"],
        "camera_view": "side" if side_share >= 0.5 else "front",
        "issues": issues,
        "score": round(1.0 - float(np.mean(ratios)), 3) if ratios else None,
        "classifier": model_probs is not None,
    }


# ---------------------------------------------------------------------------
# 3. Knowledge corpus + retrieval
# ---------------------------------------------------------------------------
def scrape_blog(url: str, article_selector: str, max_articles: int = 40, timeout: int = 8) -> List[Dict[str, str]]:
    import requests
    from bs4 import BeautifulSoup

    try:
        response = requests.get(url, timeout=timeout, headers={"User-Agent": "Voxure/1.0 (vocal coaching app)"})
        response.raise_for_status()
    except Exception as e:
        print(f"[rag] failed to fetch {url}: {e}")
        return []
    soup = BeautifulSoup(response.text, "html.parser")
    articles = []
    for post in soup.select(article_selector)[:max_articles]:
        title_tag = post.find(["h1", "h2", "h3"])
        content = post.get_text(separator=" ", strip=True)
        if len(content) < 120:
            continue
        articles.append({
            "title": title_tag.get_text(strip=True) if title_tag else "Article",
            "content": re.sub(r"\s+", " ", content)[:1500],
        })
    return articles


def load_corpus(refresh: Optional[bool] = None) -> List[Dict[str, str]]:
    """Built-in articles + blog articles cached on disk (refreshed weekly)."""
    corpus = [{**a, "source": "Voxure coaching notes"} for a in kb.ARTICLES]
    cache = os.path.join(_data_dir(), "knowledge_cache.json")
    scraped: List[Dict[str, str]] = []
    try:
        with open(cache, "r", encoding="utf-8") as f:
            cached = json.load(f)
        scraped = cached.get("articles", [])
        fresh = time.time() - cached.get("fetched", 0) < SCRAPE_TTL_SECONDS
    except (OSError, ValueError):
        fresh = False
    if refresh is None:
        refresh = os.environ.get("VOXURE_SCRAPE_BLOGS", "1") != "0" and not fresh
    if refresh:
        new: List[Dict[str, str]] = []
        for site in BLOG_SITES:
            for art in scrape_blog(site["url"], site["article_selector"]):
                new.append({**art, "source": site["name"], "tags": ""})
        # On failure keep the old articles and retry in a day, instead of
        # hitting every blog again on each analysis.
        fetched = time.time() if new else time.time() - SCRAPE_TTL_SECONDS + 24 * 3600
        scraped = new or scraped
        try:
            with open(cache, "w", encoding="utf-8") as f:
                json.dump({"fetched": fetched, "articles": scraped}, f)
        except OSError:
            pass
    return corpus + scraped


def _tokens(s: str) -> set:
    return {w for w in re.findall(r"[a-z_]+", s.lower()) if len(w) > 2}


def retrieve(query: str, query_tags: Sequence[str], corpus: List[Dict[str, str]], k: int = 4) -> List[Dict[str, str]]:
    """Rank articles by semantic similarity (sentence-transformers) plus tag overlap."""
    tags = set(query_tags)
    tag_score = np.array([len(tags & set(a.get("tags", "").split())) for a in corpus], dtype=float)
    sim: Optional[np.ndarray] = None
    try:
        from sentence_transformers import SentenceTransformer, util

        st = _cached("sentence_model", lambda: SentenceTransformer("all-MiniLM-L6-v2"))
        docs = [f"{a['title']}. {a['content']}" for a in corpus]
        emb = st.encode(docs, convert_to_tensor=True, show_progress_bar=False)
        q = st.encode(query, convert_to_tensor=True, show_progress_bar=False)
        sim = util.cos_sim(q, emb)[0].cpu().numpy()
    except Exception:
        qt = _tokens(query)
        sim = np.array([len(qt & _tokens(a["title"] + " " + a["content"])) / (len(qt) + 1) for a in corpus])
    score = sim + 0.15 * tag_score
    order = np.argsort(-score)[:k]
    return [corpus[i] for i in order if score[i] > 0]


# ---------------------------------------------------------------------------
# 4. History / progress
# ---------------------------------------------------------------------------
def progress_notes(current: Dict[str, Any], history: List[Dict[str, Any]]) -> List[str]:
    """Plain-language comparisons with previous sessions (newest first)."""
    notes: List[str] = []
    prev = next((h for h in history if h.get("vocal", {}).get("available")), None)
    cur_vocal = current.get("vocal", {})
    if prev and cur_vocal.get("available"):
        deltas = {
            k: cur_vocal["scores"][k] - prev["vocal"]["scores"].get(k, cur_vocal["scores"][k])
            for k in kb.VOCAL_QUALITIES
        }
        best = max(deltas, key=deltas.get)
        worst = min(deltas, key=deltas.get)
        if deltas[best] >= 0.05:
            notes.append(f"{kb.QUALITY_LABELS[best]} improved by {round(deltas[best] * 100)} points since your last session.")
        if deltas[worst] <= -0.05:
            notes.append(f"{kb.QUALITY_LABELS[worst]} dropped by {round(-deltas[worst] * 100)} points since your last session.")
    prev_p = next((h for h in history if h.get("posture", {}).get("available")), None)
    cur_p = current.get("posture", {})
    if prev_p and cur_p.get("available"):
        before = {k for k, v in prev_p["posture"]["issues"].items() if v.get("detected")}
        now = {k for k, v in cur_p["issues"].items() if v.get("detected")}
        fixed = before - now
        new = now - before
        if fixed:
            notes.append("No longer flagged: " + ", ".join(kb.POSTURE_LABELS[k].lower() for k in sorted(fixed)) + ".")
        if new:
            notes.append("Newly flagged: " + ", ".join(kb.POSTURE_LABELS[k].lower() for k in sorted(new)) + ".")
    if len(history) >= 3:
        notes.append(f"This is session {len(history) + 1} in your journal — consistency pays off.")
    return notes


# ---------------------------------------------------------------------------
# 5. Critique generation
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are Voxure, a warm, precise vocal coach who understands how posture affects "
    "breath, phonation and resonance. Ground every comment in the measurements provided, "
    "tailor advice to the singer's voice type, role, genre and goals, and never invent "
    "measurements. Use the expert notes where relevant. Write Markdown with these sections: "
    "## Summary, ## What went well, ## Posture, ## Vocal technique, ## Exercises for this week "
    "(3 numbered exercises), ## Next goal. Keep it under 450 words."
)


def _describe_analysis(result: Dict[str, Any]) -> str:
    lines = []
    vocal = result.get("vocal", {})
    if vocal.get("available"):
        lines.append("Vocal quality scores (0–100, higher is better):")
        for k in [*kb.VOCAL_QUALITIES, "strain"]:
            lines.append(f"- {kb.QUALITY_LABELS[k]}: {round(vocal['scores'][k] * 100)}")
        if vocal.get("late_vs_early") is not None:
            lines.append(f"- Change in overall tone quality from the first to the last third: {round(vocal['late_vs_early'] * 100):+d}")
    else:
        lines.append(f"Vocal analysis unavailable: {vocal.get('reason', 'unknown')}")
    posture = result.get("posture", {})
    if posture.get("available"):
        lines.append(f"Posture (camera view: {posture['camera_view']}, {posture['frames_with_person']} frames analysed):")
        for k, v in posture["issues"].items():
            if not v["assessable"]:
                continue
            state = "DETECTED" if v["detected"] else "ok"
            seg = ""
            if v["detected"] and v["segments"]:
                seg = " at " + ", ".join(f"{a:.0f}–{b:.0f}s" for a, b in v["segments"][:3])
            lines.append(f"- {kb.POSTURE_LABELS[k]}: {state} ({round(v['frame_ratio'] * 100)}% of frames){seg}")
    else:
        lines.append(f"Posture analysis unavailable: {posture.get('reason', 'unknown')}")
    return "\n".join(lines)


def _profile_text(user: Dict[str, Any]) -> str:
    parts = [
        f"Voice type: {user.get('singer_type') or 'not given'}",
        f"Role: {user.get('role') or 'not given'}",
        f"Age: {user.get('age') or 'not given'}",
        f"Genres practised: {', '.join(user.get('genres_practiced') or []) or 'not given'}",
        f"Genres they want to learn: {', '.join(user.get('genres_learn') or []) or 'not given'}",
        f"Goals: {user.get('goals') or 'not given'}",
        f"Progress so far: {user.get('progress') or 'not given'}",
    ]
    return "\n".join(parts)


def build_prompt(result: Dict[str, Any], user: Dict[str, Any], details: Dict[str, Any],
                 articles: List[Dict[str, str]], notes: List[str]) -> str:
    advice = "\n\n".join(f"[{a.get('source', '')}] {a['title']}: {a['content'][:700]}" for a in articles)
    genre = details.get("genre") or ""
    extra = [kb.GENRE_NOTES.get(genre, ""), kb.ROLE_NOTES.get(user.get("role", ""), "")]
    return (
        f"Singer profile:\n{_profile_text(user)}\n\n"
        f"Performance: {details.get('song') or 'untitled'} ({genre or 'genre not given'})\n"
        f"Singer's description: {details.get('description') or 'none'}\n"
        f"Lyrics excerpt: {(details.get('lyrics') or '')[:600] or 'none'}\n\n"
        f"Measurements:\n{_describe_analysis(result)}\n\n"
        f"Progress compared with earlier sessions:\n" + ("\n".join(f"- {n}" for n in notes) or "- first session") + "\n\n"
        f"Expert notes:\n{advice}\n\n{' '.join(x for x in extra if x)}\n\n"
        "Write the critique now."
    )


class _LLM:
    """Lazy, cached chat model: llama-cpp (GGUF) or Hugging Face transformers."""

    def __init__(self) -> None:
        self.kind = None
        self.name = ""
        gguf = os.environ.get("VOXURE_LLM_GGUF")
        if gguf and os.path.exists(gguf):
            from llama_cpp import Llama

            self.model = Llama(model_path=gguf, n_ctx=4096, verbose=False)
            self.kind, self.name = "llama.cpp", os.path.basename(gguf)
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        cuda = torch.cuda.is_available()
        model_id = os.environ.get("VOXURE_LLM_MODEL") or (
            "meta-llama/Llama-3.2-3B-Instruct" if cuda else "meta-llama/Llama-3.2-1B-Instruct"
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.float16 if cuda else torch.float32
        )
        self.model.to("cuda" if cuda else "cpu").eval()
        self.kind, self.name = "transformers", model_id

    def chat(self, system: str, user: str, max_new_tokens: int = 700) -> str:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        if self.kind == "llama.cpp":
            out = self.model.create_chat_completion(messages=messages, max_tokens=max_new_tokens, temperature=0.6)
            return out["choices"][0]["message"]["content"].strip()
        import torch

        inputs = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.6,
                top_p=0.9,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        return self.tokenizer.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()


def get_llm() -> Optional[_LLM]:
    if os.environ.get("VOXURE_LLM", "auto").lower() == "off":
        return None
    with _cache_lock:
        if "llm_error" in _cache:
            return None
    try:
        return _cached("llm", _LLM)
    except Exception as exc:
        print(f"[rag] language model unavailable, using rule-based critique: {exc}")
        with _cache_lock:
            _cache["llm_error"] = str(exc)
        return None


def rule_based_critique(result: Dict[str, Any], user: Dict[str, Any], details: Dict[str, Any],
                        articles: List[Dict[str, str]], notes: List[str]) -> str:
    """Deterministic critique used when no language model is available."""
    out: List[str] = []
    vocal = result.get("vocal", {})
    posture = result.get("posture", {})
    detected = [k for k, v in posture.get("issues", {}).items() if v.get("detected")] if posture.get("available") else []
    scores = vocal.get("scores", {}) if vocal.get("available") else {}
    ranked = sorted(kb.VOCAL_QUALITIES, key=lambda k: scores.get(k, 0), reverse=True) if scores else []

    out.append("## Summary")
    summary = []
    if result["scores"].get("overall") is not None:
        summary.append(f"Overall this performance scored **{round(result['scores']['overall'] * 100)}/100**.")
    if ranked:
        summary.append(
            f"Your strongest area was **{kb.QUALITY_LABELS[ranked[0]].lower()}**, and the area with the most room "
            f"to grow was **{kb.QUALITY_LABELS[ranked[-1]].lower()}**."
        )
    if posture.get("available"):
        summary.append(
            "Your posture stayed well aligned throughout." if not detected else
            f"Posture-wise, watch out for {', '.join(kb.POSTURE_LABELS[k].lower() for k in detected)}."
        )
    out.append(" ".join(summary) or "Here is your feedback for this session.")

    out.append("\n## What went well")
    good = [f"- {kb.QUALITY_LABELS[k]} ({round(scores[k] * 100)}/100)" for k in ranked if scores.get(k, 0) >= 0.6][:3]
    if posture.get("available"):
        ok = [kb.POSTURE_LABELS[k] for k, v in posture["issues"].items() if v["assessable"] and not v["detected"]]
        if ok:
            good.append("- No problems with: " + ", ".join(o.lower() for o in ok[:4]))
    out.append("\n".join(good) or "- You recorded a full performance to learn from — that's the first step.")

    out.append("\n## Posture")
    if not posture.get("available"):
        out.append(posture.get("reason", "Posture could not be analysed."))
    elif not detected:
        out.append("Ears, shoulders and hips stayed stacked. Keep this alignment as you add movement.")
    else:
        for k in detected:
            v = posture["issues"][k]
            when = ""
            if v["segments"]:
                when = " (most noticeable at " + ", ".join(f"{a:.0f}–{b:.0f}s" for a, b in v["segments"][:2]) + ")"
            out.append(f"- **{kb.POSTURE_LABELS[k]}** in {round(v['frame_ratio'] * 100)}% of frames{when}. {kb.POSTURE_CUES[k]}")
    if posture.get("available") and posture.get("camera_view") == "front":
        out.append("\n_Record from the side next time to also check head, back and pelvis alignment._")

    out.append("\n## Vocal technique")
    if not scores:
        out.append(vocal.get("reason", "The vocal analysis was not available for this recording."))
    else:
        for k in ranked[::-1][:2]:
            out.append(f"- **{kb.QUALITY_LABELS[k]}** scored {round(scores[k] * 100)}/100. {kb.QUALITY_TIPS[k]}")
        if scores.get("strain", 1) < 0.5:
            grbas = vocal.get("strain_grbas")
            level = f" (GRBAS strain ≈ {grbas})" if grbas is not None else ""
            out.append(f"- Some vocal strain was detected{level}. {kb.QUALITY_TIPS['strain']}")
        if vocal.get("late_vs_early") is not None and vocal["late_vs_early"] < -0.05:
            out.append("- Your tone quality dipped in the final third, which is a stamina signal. Pace the earlier sections.")

    out.append("\n## Exercises for this week")
    for i, a in enumerate(articles[:3], 1):
        first = a["content"].split(". ")
        tip = ". ".join(first[-2:]).strip()
        out.append(f"{i}. **{a['title']}** — {tip}")
    genre_note = kb.GENRE_NOTES.get(details.get("genre") or "", "")
    if genre_note:
        out.append(f"\n_{details.get('genre')} focus:_ {genre_note}")

    out.append("\n## Next goal")
    target = ranked[-1] if ranked else None
    goal = user.get("goals")
    if target:
        out.append(f"Aim to raise {kb.QUALITY_LABELS[target].lower()} by 5–10 points in your next session"
                   + (f", working toward your goal: “{goal}”." if goal else "."))
    else:
        out.append(f"Record another take, working toward your goal: “{goal}”." if goal else "Record another take next week and compare.")
    if notes:
        out.append("\n**Progress:** " + " ".join(notes))
    return "\n".join(out)


# ---------------------------------------------------------------------------
# 6. Optional media: Dia narration, DiffSinger demo, Deforum video
# ---------------------------------------------------------------------------
def _plain_text(markdown: str) -> str:
    text = re.sub(r"[#*_>`]", "", markdown)
    return re.sub(r"\n+", " ", text).strip()


def narrate(critique: str, out_wav: str) -> str:
    try:
        from dia.model import Dia  # pip install git+https://github.com/nari-labs/dia
    except ImportError:
        sys.path.append(os.path.join(project_root, "dia"))
        from dia.model import Dia  # type: ignore
    import soundfile as sf

    import torch

    model_id = os.environ.get("VOXURE_DIA_MODEL", "nari-labs/Dia-1.6B-0626")

    def load():
        dtype = "float16" if torch.cuda.is_available() else "float32"
        try:
            return Dia.from_pretrained(model_id, compute_dtype=dtype)
        except TypeError:  # older Dia releases had no compute_dtype
            return Dia.from_pretrained(model_id)

    dia = _cached("dia", load)
    sentences = re.split(r"(?<=[.!?])\s+", _plain_text(critique))
    chunks, cur = [], ""
    for s in sentences:  # Dia produces ~20 s per call; keep chunks short
        if len(cur) + len(s) > 220 and cur:
            chunks.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        chunks.append(cur)
    pause = np.zeros(int(0.35 * 44100), dtype=np.float32)
    audio = []
    for c in chunks:
        audio += [np.asarray(dia.generate(f"[S1] {c}"), dtype=np.float32).ravel(), pause]
    sf.write(out_wav, np.concatenate(audio), 44100)
    return out_wav


def sung_demo(lyrics: str, session_dir: str) -> str:
    root = os.environ.get("VOXURE_DIFFSINGER_DIR") or os.path.join(project_root, "DiffSinger")
    script = os.path.join(root, "scripts", "infer.py")
    if not os.path.exists(script):
        raise FileNotFoundError(f"DiffSinger not found at {root} (set VOXURE_DIFFSINGER_DIR).")
    lyrics_txt = os.path.join(session_dir, "lyrics.txt")
    out_wav = os.path.join(session_dir, "sung_demo.wav")
    with open(lyrics_txt, "w", encoding="utf-8") as f:
        f.write(lyrics)
    subprocess.run(
        [sys.executable, script,
         "--config", os.path.join(root, "configs", "base.yaml"),
         "--checkpoint", os.path.join(root, "checkpoint.pth"),
         "--input", lyrics_txt, "--output", out_wav],
        cwd=root, check=True, timeout=900, capture_output=True,
    )
    if not os.path.exists(out_wav):
        raise RuntimeError("DiffSinger finished without writing an output file.")
    return out_wav


def posture_video(session_dir: str) -> Optional[str]:
    script = os.environ.get("VOXURE_DEFORUM_SCRIPT")
    if not script or not os.path.exists(script):
        return None
    prompt_file = os.path.join(session_dir, "deforum_prompt.txt")
    out_mp4 = os.path.join(session_dir, "posture.mp4")
    with open(prompt_file, "w", encoding="utf-8") as f:
        f.write("A professional singer standing upright with relaxed shoulders and an open jaw, "
                "demonstrating ideal singing posture, studio lighting, cinematic")
    subprocess.run(
        [sys.executable, script, "--prompt_file", prompt_file, "--output_path", out_mp4,
         "--num_frames", "120", "--width", "512", "--height", "768", "--seed", "42"],
        check=True, timeout=1800, capture_output=True,
    )
    return out_mp4 if os.path.exists(out_mp4) else None


def combine_media(narration: Optional[str], demo: Optional[str], video: Optional[str], session_dir: str) -> Optional[str]:
    """Narration (+ sung demo) as one track; laid over the posture video if there is one."""
    if not narration:
        return None
    from moviepy import AudioFileClip, VideoFileClip, concatenate_audioclips
    from moviepy.video.fx import Loop

    clips = [AudioFileClip(narration)] + ([AudioFileClip(demo)] if demo else [])
    combined = concatenate_audioclips(clips) if len(clips) > 1 else clips[0]
    try:
        if not video:
            out = os.path.join(session_dir, "coaching_audio.wav")
            combined.write_audiofile(out, logger=None)
            return out
        out = os.path.join(session_dir, "coaching_video.mp4")
        with VideoFileClip(video) as v:
            if v.duration < combined.duration:
                v = v.with_effects([Loop(n=int(combined.duration // v.duration) + 1)])
            v.subclipped(0, combined.duration).with_audio(combined).write_videofile(
                out, codec="libx264", audio_codec="aac", logger=None
            )
        return out
    finally:
        for c in clips:
            c.close()


# ---------------------------------------------------------------------------
# 7. Orchestration
# ---------------------------------------------------------------------------
def analyze_performance(
    video_path: str,
    user: Optional[Dict[str, Any]] = None,
    details: Optional[Dict[str, Any]] = None,
    history: Optional[List[Dict[str, Any]]] = None,
    audio_path: Optional[str] = None,
    options: Optional[Dict[str, bool]] = None,
    progress: Optional[ProgressFn] = None,
    cancelled: Optional[Callable[[], bool]] = None,
    session_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Analyse one performance video and write a personalised critique.

    Returns a JSON-serialisable dict that the UI stores in the journal.
    """
    user = user or {}
    details = details or {}
    history = history or []
    options = options or {}
    report = progress or (lambda f, m: None)
    is_cancelled = cancelled or (lambda: False)

    def check() -> None:
        if is_cancelled():
            raise Cancelled()

    if not session_dir:
        from app import data_manager

        session_dir = os.path.join(data_manager.sessions_dir(user.get("id", "")), time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(session_dir, exist_ok=True)

    result: Dict[str, Any] = {
        "song": details.get("song", ""),
        "genre": details.get("genre", ""),
        "lyrics": details.get("lyrics", ""),
        "performance_description": details.get("description", ""),
        "source": details.get("source", "upload"),
        "video_path": video_path,
        "session_dir": session_dir,
        "warnings": [],
        "media": {},
    }

    # -- audio ---------------------------------------------------------------
    report(0.02, "Extracting the audio track…")
    wav = audio_path
    if not wav:
        try:
            wav = extract_audio(video_path, os.path.join(session_dir, "audio.wav"))
        except Exception as exc:
            result["warnings"].append(str(exc))
            wav = None
    check()
    if wav:
        report(0.08, "Scoring breath control, agility, phonation, resonance and stamina…")
        try:
            result["vocal"] = analyze_voice(wav, lambda f: report(0.08 + 0.2 * f, "Scoring vocal qualities…"))
        except Exception as exc:
            result["vocal"] = {"available": False, "reason": f"Vocal analysis failed: {exc}"}
    else:
        result["vocal"] = {
            "available": False,
            "reason": "No microphone audio was recorded." if details.get("source") == "live"
            else "This recording has no audio track.",
        }
    check()

    # -- posture -------------------------------------------------------------
    report(0.3, "Analysing your posture frame by frame…")
    try:
        result["posture"] = analyze_posture_video(
            video_path, lambda f: report(0.3 + 0.3 * f, "Analysing your posture frame by frame…"), is_cancelled
        )
    except Exception as exc:
        result["posture"] = {"available": False, "reason": f"Posture analysis failed: {exc}"}
    check()
    if not result["vocal"].get("available") and not result["posture"].get("available"):
        raise RuntimeError(
            "Neither the voice nor the posture could be analysed.\n"
            f"• Voice: {result['vocal'].get('reason')}\n• Posture: {result['posture'].get('reason')}"
        )

    vocal_score = _mean(list(result["vocal"]["scores"].values())) if result["vocal"].get("available") else None
    posture_score = result["posture"].get("score") if result["posture"].get("available") else None
    result["scores"] = {
        "vocal": vocal_score,
        "posture": posture_score,
        "overall": _mean([vocal_score, posture_score]),
    }

    # -- retrieval -----------------------------------------------------------
    report(0.62, "Finding coaching advice for what we found…")
    detected = [k for k, v in result["posture"].get("issues", {}).items() if v.get("detected")]
    weak = sorted(result["vocal"].get("scores", {}), key=lambda k: result["vocal"]["scores"][k])[:2]
    query_tags = detected + weak + (["posture"] if detected else [])
    query = " ".join(
        [kb.POSTURE_LABELS[k] for k in detected]
        + [kb.QUALITY_LABELS[k] for k in weak]
        + [details.get("genre", ""), user.get("goals", "")]
    ) or "singing technique posture breath support"
    try:
        corpus = load_corpus()
    except Exception as exc:
        result["warnings"].append(f"Blog articles unavailable: {exc}")
        corpus = [{**a, "source": "Voxure coaching notes"} for a in kb.ARTICLES]
    articles = retrieve(query, query_tags, corpus, k=4)
    result["retrieved"] = [{"title": a["title"], "source": a.get("source", "")} for a in articles]
    notes = progress_notes(result, history)
    result["progress_notes"] = notes
    check()

    # -- critique --------------------------------------------------------------
    report(0.68, "Writing your personalised critique…")
    llm = get_llm()
    critique = ""
    if llm is not None:
        try:
            report(0.7, f"Writing your critique with {llm.name}…")
            critique = llm.chat(SYSTEM_PROMPT, build_prompt(result, user, details, articles, notes))
            result["critique_source"] = llm.name
        except Exception as exc:
            result["warnings"].append(f"Language model failed ({exc}); used rule-based feedback instead.")
    elif os.environ.get("VOXURE_LLM", "auto").lower() != "off":
        reason = _cache.get("llm_error", "not installed")
        result["warnings"].append(
            f"Language model unavailable ({reason[:200]}); used Voxure's rule-based coach. "
            "See README → 'Llama critique' to enable it."
        )
    if not critique:
        critique = rule_based_critique(result, user, details, articles, notes)
        result["critique_source"] = "rule-based"
    result["critique"] = critique
    check()

    # -- optional media --------------------------------------------------------
    narration = demo = video = None
    if options.get("narration"):
        report(0.9, "Recording spoken feedback with Dia…")
        try:
            narration = narrate(critique, os.path.join(session_dir, "narration.wav"))
            result["media"]["narration"] = narration
        except Exception as exc:
            result["warnings"].append(f"Narration skipped: {exc}")
    if options.get("sung_demo") and details.get("lyrics", "").strip():
        report(0.94, "Synthesising a sung demo with DiffSinger…")
        try:
            demo = sung_demo(details["lyrics"], session_dir)
            result["media"]["sung_demo"] = demo
        except Exception as exc:
            result["warnings"].append(f"Sung demo skipped: {exc}")
    if narration:
        try:
            video = posture_video(session_dir)
            combined = combine_media(narration, demo, video, session_dir)
            if combined:
                result["media"]["coaching"] = combined
        except Exception as exc:
            result["warnings"].append(f"Could not combine the coaching media: {exc}")

    report(1.0, "Done")
    with open(os.path.join(session_dir, "result.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return result


# ---------------------------------------------------------------------------
# Back-compatible wrappers
# ---------------------------------------------------------------------------
def generate_rag_critique(lyrics: str, performance_description: str, posture_description: str = "",
                          vocal_technique_description: str = "", video_path: Optional[str] = None,
                          user_profile: Optional[Dict[str, Any]] = None):
    """Older API: returns (critique, entry).  Analyses ``video_path`` when given."""
    details = {"lyrics": lyrics, "description": performance_description}
    if video_path:
        entry = analyze_performance(video_path, user=user_profile, details=details)
        return entry["critique"], entry
    result = {"vocal": {"available": False, "reason": vocal_technique_description or "no recording"},
              "posture": {"available": False, "reason": posture_description or "no recording"},
              "scores": {"overall": None}}
    articles = retrieve(performance_description or "singing technique", [], load_corpus(refresh=False))
    critique = rule_based_critique(result, user_profile or {}, details, articles, [])
    return critique, {**details, "critique": critique}


def invoke_critique(lyrics: str, perf_description: str, video_path: Optional[str] = None):
    if not video_path:
        raise ValueError("invoke_critique needs a video_path")
    return analyze_performance(
        video_path,
        details={"lyrics": lyrics, "description": perf_description},
        options={"narration": True, "sung_demo": bool(lyrics.strip())},
    )
