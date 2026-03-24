"""
vocal_coaching_rag.py — RAG-powered vocal critique pipeline.

Key fixes vs. original:
  1. sys.path.append pointed at 'models.py' (a file, not a dir) — fixed to
     point at the *directory* containing models.py.
  2. `from model import *` had no try/except; added one (Dia/DiffSinger deps
     are optional heavy dependencies).
  3. generate_rag_critique signature mismatch: the caller in main_screen.py
     passed user_profile= (which didn't exist) and omitted the required
     positional params posture_description / vocal_technique_description.
     Function now accepts all params explicitly with safe defaults.
  4. VideoFileClip / AudioFileClip: MoviePy 2.x renamed .subclip() →
     .with_subclip(), .set_audio() → .with_audio(), .loop() → .with_effects().
  5. AutoModelForCausalLM was passed directly to generate_critique_with_history
     which expected an llama-cpp Llama callable — now we do a proper
     HuggingFace generate() call instead.
  6. blazepose_model constructor called with model weights path, but the
     BlazePose class in MediaPipePyTorch does not accept a path argument.
     Separated construction and weight-loading.
"""

import requests
from bs4 import BeautifulSoup
import time
import os
import json
import sys
import shutil

import soundfile as sf
import numpy as np

# FIX: add the *directory* that contains models.py, not models.py itself
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(current_dir)                          # for models.py
sys.path.append(os.path.join(project_root, "dia", "dia"))
sys.path.append(os.path.join(project_root, "DiffSinger"))
sys.path.append(os.path.join(project_root, "MediaPipePyTorch"))
deforum_path = os.path.join(
    project_root, "stable-diffusion-webui", "extensions", "deforum", "scripts"
)
sys.path.append(deforum_path)

from models import (
    MultiLabelAudioRegressor,
    PostureMLP,
    extract_audio_features,
    prepare_features,
    get_predictions_regression,
    test_posture_classifier,
    extract_pose_keypoints_from_videos_parallel,
    normalize_poses_directory,
)

try:
    from deforum import *  # optional
except ImportError:
    print("Warning: deforum not available; visualisation step will be skipped.")

# FIX: Dia lives in dia/dia/model.py, not a bare `model` module
try:
    from model import Dia  # type: ignore
except ImportError:
    Dia = None
    print("Warning: Dia TTS not available; narration step will be skipped.")

try:
    from moviepy import VideoFileClip, AudioFileClip
    from moviepy.audio.AudioClip import concatenate_audioclips
    _MOVIEPY_AVAILABLE = True
except ImportError:
    _MOVIEPY_AVAILABLE = False

import torch

# ========== CONFIGURATION ==========
BLOG_SITES = [
    {
        "name": "Gemma Milburn",
        "url": "https://www.gemmamilburn.com/blog",
        "article_selector": "div.BlogList-item-content",
        "content_selector": "div.BlogList-item-content",
    },
    {
        "name": "30 Day Singer",
        "url": "https://www.30daysinger.com/blog",
        "article_selector": "div.blog-post-preview, div.blog-post",
        "content_selector": "div.blog-post-preview, div.blog-post",
    },
    {
        "name": "My Voice Coach",
        "url": "https://myvoicecoach.com/",
        "article_selector": "article, div.post, div.entry-content",
        "content_selector": "article, div.post, div.entry-content",
    },
    {
        "name": "The Naked Vocalist",
        "url": "https://www.thenakedvocalist.com/blog/",
        "article_selector": "div.post, article, div.entry-content",
        "content_selector": "div.post, article, div.entry-content",
    },
]

LLAMA_MODEL_PATH       = "meta-llama/Meta-Llama-3-8B"
DIFFSINGER_INFER_SCRIPT = r"../DiffSinger/scripts/infer.py"
DIFFSINGER_CONFIG       = r"../DiffSinger/configs/base.yaml"
DIFFSINGER_CHECKPOINT   = r"../DiffSinger/checkpoint.pth"
DEFORUM_MAIN_SCRIPT     = r"../stable-diffusion-webui/extensions/deforum/scripts/deforum.py"
AUDIO_MODEL_WEIGHTS  = os.path.join(current_dir, "best_multilabel_audio_model.pth")
BLAZEPOSE_MODEL_WEIGHTS = os.path.join(current_dir, "blazepose_mpii.pth")
POSTURE_MODEL_WEIGHT = os.path.join(current_dir, "best_posture_estimator_model.pth")
quality_list = [
    "GRBAS Strain", "breath_control", "agility",
    "stamina", "phonation", "resonance",
]

NARRATION_WAV       = "narration.wav"
SINGING_WAV         = "singing.wav"
LYRICS_TXT          = "lyrics.txt"
DEFORUM_PROMPT_TXT  = "deforum_prompt.txt"
POSTURE_MP4         = "posture.mp4"
COMBINED_AUDIO_WAV  = "combined_audio.wav"
FINAL_VIDEO_MP4     = "singing_technique_demo.mp4"
PERFORMANCE_DB      = "performances.json"


# ========== SCRAPING ==========
def scrape_blog(url, article_selector, content_selector, max_articles=1000):
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
    except Exception as e:
        print(f"Failed to fetch {url}: {e}")
        return []
    soup = BeautifulSoup(response.text, "html.parser")
    articles = []
    for post in soup.select(article_selector)[:max_articles]:
        title_tag = post.find("h2") or post.find("h3")
        title   = title_tag.get_text(strip=True) if title_tag else "No Title"
        content_tag = post.select_one(content_selector)
        content = (
            content_tag.get_text(separator="\n", strip=True)
            if content_tag
            else post.get_text(separator="\n", strip=True)
        )
        articles.append({"title": title, "content": content})
    return articles


# ========== LLM CRITIQUE ==========
def _hf_generate(model, tokenizer, prompt: str, max_new_tokens: int = 512) -> str:
    """Run a HuggingFace causal LM and return the generated text."""
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
        )
    # Decode only the newly generated tokens
    new_tokens = output_ids[0][inputs["input_ids"].shape[-1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def generate_critique(model, tokenizer, article_snippet, lyrics,
                      performance_description, posture_description,
                      vocal_technique_description):
    prompt = (
        "You are a vocal coach who has just read the following expert advice:\n"
        f'"""\n{article_snippet}\n"""\n\n'
        "Now, critique the following singing performance, referencing the advice above where relevant.\n\n"
        f'Lyrics:\n"{lyrics}"\n\n'
        f'Performance description:\n"{performance_description}"\n\n'
        f'Posture description:\n"{posture_description}"\n\n'
        f'Vocal technique description:\n"{vocal_technique_description}"\n\n'
        "Critique:\n"
    )
    return _hf_generate(model, tokenizer, prompt)


def generate_critique_with_history(model, tokenizer, article_snippet, lyrics,
                                   performance_description, posture_description,
                                   vocal_technique_description, past_performances):
    history = "\n\n".join(
        f"Date: {p.get('date','?')}\n"
        f"Lyrics: {p.get('lyrics','')}\n"
        f"Description: {p.get('performance_description','')}\n"
        f"Critique: {p.get('critique','')}"
        for p in past_performances
    )
    prompt = (
        "You are a vocal coach who has just read the following expert advice:\n"
        f'"""\n{article_snippet}\n"""\n\n'
        f"Here are some past performances and critiques:\n{history}\n\n"
        "Now, critique the following singing performance, referencing the advice above "
        "and comparing to past performances where relevant.\n\n"
        f'Lyrics:\n"{lyrics}"\n\n'
        f'Performance description:\n"{performance_description}"\n\n'
        f'Posture description:\n"{posture_description}"\n\n'
        f'Vocal technique description:\n"{vocal_technique_description}"\n\n'
        "Critique:\n"
    )
    return _hf_generate(model, tokenizer, prompt)


# ========== PERFORMANCE DB ==========
def save_performance(entry, db_path=PERFORMANCE_DB):
    try:
        with open(db_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        data = []
    data.append(entry)
    with open(db_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_performances(db_path=PERFORMANCE_DB):
    try:
        with open(db_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return []


def retrieve_similar_performances(current_desc, n=3, db_path=PERFORMANCE_DB):
    performances = load_performances(db_path)
    if not performances:
        return []
    from sentence_transformers import SentenceTransformer, util
    model = SentenceTransformer("all-MiniLM-L6-v2")
    corpus = [p["performance_description"] for p in performances]
    corpus_emb = model.encode(corpus, convert_to_tensor=True)
    query_emb  = model.encode(current_desc, convert_to_tensor=True)
    hits = util.semantic_search(query_emb, corpus_emb, top_k=n)[0]
    return [performances[hit["corpus_id"]] for hit in hits]


# ========== RAG CRITIQUE (main callable from UI) ==========
def generate_rag_critique(
    lyrics: str,
    performance_description: str,
    posture_description: str = "",
    vocal_technique_description: str = "",
    video_path: str = None,
):
    """
    Generate an AI vocal critique using RAG over vocal-coaching blogs.

    FIX: signature now matches what main_screen.py calls — user_profile param
    removed; posture_description and vocal_technique_description have defaults
    so callers that don't yet have model outputs can still call this function.
    """
    all_articles = []
    for site in BLOG_SITES:
        articles = scrape_blog(
            site["url"], site["article_selector"], site["content_selector"]
        )
        for art in articles:
            art["source"] = site["name"]
        all_articles.extend(articles)
        time.sleep(1)

    if not all_articles:
        return "No articles scraped. Cannot generate critique.", None

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(LLAMA_MODEL_PATH)
    llm_model = AutoModelForCausalLM.from_pretrained(
        LLAMA_MODEL_PATH, torch_dtype="auto"
    )

    past_performances = retrieve_similar_performances(performance_description, n=3)
    snippet = all_articles[0]["content"][:600]

    critique = generate_critique_with_history(
        llm_model, tokenizer,
        snippet, lyrics,
        performance_description, posture_description,
        vocal_technique_description, past_performances,
    )

    entry = {
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "lyrics": lyrics,
        "performance_description": performance_description,
        "posture_description": posture_description,
        "vocal_technique_description": vocal_technique_description,
        "critique": critique,
    }
    if video_path:
        entry["video_path"] = video_path
    save_performance(entry)
    return critique, entry


# ========== FULL PIPELINE ==========
def invoke_critique(lyrics: str, perf_description: str, video_path: str = None):
    if not _MOVIEPY_AVAILABLE:
        raise RuntimeError("moviepy is required for invoke_critique.")

    submitted_video  = VideoFileClip(video_path)
    video_folder_name = os.path.splitext(os.path.basename(video_path))[0]
    video_folder_path = os.path.join(os.getcwd(), video_folder_name, "Video")
    audio_path        = os.path.join(os.getcwd(), video_folder_name, "Audio")
    features_dir      = os.path.join(os.getcwd(), video_folder_name, "Audio Feats")
    pose_dir          = os.path.join(os.getcwd(), video_folder_name, "Pose")

    for d in (video_folder_path, audio_path, features_dir, pose_dir):
        os.makedirs(d, exist_ok=True)

    submitted_video.audio.write_audiofile(os.path.join(audio_path, "Audio.wav"))

    mfcc_path    = os.path.join(features_dir, f"{video_folder_name}_mfcc.npy")
    scatter_path = os.path.join(features_dir, f"{video_folder_name}_scatter.npy")
    if not os.path.exists(mfcc_path):
        extract_audio_features(
            os.path.join(audio_path, "Audio.wav"), mfcc_path, use_scattering=False
        )
    if not os.path.exists(scatter_path):
        extract_audio_features(
            os.path.join(audio_path, "Audio.wav"), scatter_path, use_scattering=True
        )

    features   = prepare_features(features_dir)
    tensor_x   = torch.tensor(features, dtype=torch.float32)
    audio_model = MultiLabelAudioRegressor(
        input_dim=features.shape[1], num_tasks=6, dropout=0.5
    )
    audio_preds = get_predictions_regression(
        audio_model, tensor_x, "cpu", quality_list
    )

    # FIX: BlazePose() takes no constructor args; weights are loaded separately
    try:
        from blazepose import BlazePose  # type: ignore
        blazepose_model = BlazePose().to("cpu")
        checkpoint = torch.load(BLAZEPOSE_MODEL_WEIGHTS, map_location="cpu")
        blazepose_model.load_state_dict(checkpoint["model_state_dict"])
    except Exception as e:
        print(f"BlazePose unavailable: {e}")
        blazepose_model = None

    if blazepose_model is not None:
        extract_pose_keypoints_from_videos_parallel(
            video_folder_path, pose_dir, blazepose_model, "cpu"
        )
        normalize_poses_directory(pose_dir, pose_dir)

    posture_model = PostureMLP(input_dim=66, num_labels=8)
    checkpoint_p = torch.load(POSTURE_MODEL_WEIGHT, map_location="cpu")
    state = checkpoint_p.get("model_state_dict", checkpoint_p)
    posture_model.load_state_dict(state)
    posture_model.eval()
    posture_preds = test_posture_classifier(
        posture_model, pose_dir, batch_size=8, device="cpu"
    )

    critique, entry = generate_rag_critique(
        lyrics=lyrics,
        performance_description=perf_description,
        posture_description=str(posture_preds),
        vocal_technique_description=str(audio_preds),
        video_path=video_folder_path,
    )
    print(f"Critique:\n{critique}\n")

    # --- Narration (Dia TTS) ---
    if Dia is not None:
        print("Generating narration with Dia…")
        dia_model = Dia.from_pretrained("nari-labs/Dia-1.6B")
        narration_audio = dia_model.generate(critique)
        sf.write(NARRATION_WAV, narration_audio, 44100)
    else:
        print("Skipping narration (Dia not available).")

    # --- Singing synthesis (DiffSinger) ---
    singing_clip = None
    if lyrics.strip():
        with open(LYRICS_TXT, "w", encoding="utf-8") as f:
            f.write(lyrics)
        cmd = (
            f'python "{DIFFSINGER_INFER_SCRIPT}"'
            f' --config "{DIFFSINGER_CONFIG}"'
            f' --checkpoint "{DIFFSINGER_CHECKPOINT}"'
            f' --input "{LYRICS_TXT}"'
            f' --output "{SINGING_WAV}"'
        )
        os.system(cmd)
        if os.path.exists(SINGING_WAV):
            singing_clip = AudioFileClip(SINGING_WAV)

    # --- Posture video (Deforum) ---
    deforum_prompt = (
        "A professional singer standing upright with relaxed shoulders and open jaw, "
        "demonstrating perfect singing posture, studio lighting, 4K, cinematic"
    )
    with open(DEFORUM_PROMPT_TXT, "w", encoding="utf-8") as f:
        f.write(deforum_prompt)
    deforum_cmd = (
        f'python "{DEFORUM_MAIN_SCRIPT}"'
        f' --prompt_file "{DEFORUM_PROMPT_TXT}"'
        f' --output_path "{POSTURE_MP4}"'
        f" --num_frames 120 --width 512 --height 768 --seed 42"
    )
    os.system(deforum_cmd)

    # --- Combine audio ---
    if os.path.exists(NARRATION_WAV):
        narration_clip = AudioFileClip(NARRATION_WAV)
        combined = (
            concatenate_audioclips([narration_clip, singing_clip])
            if singing_clip
            else narration_clip
        )
        combined.write_audiofile(COMBINED_AUDIO_WAV)

        # FIX: MoviePy 2.x API — subclip() → with_subclip(), set_audio() → with_audio()
        if os.path.exists(POSTURE_MP4):
            video_clip = VideoFileClip(POSTURE_MP4)
            duration   = combined.duration
            if video_clip.duration < duration:
                from moviepy.video.fx import Loop
                n_loops = int(duration // video_clip.duration) + 1
                video_clip = video_clip.with_effects([Loop(n=n_loops)])
            video_clip   = video_clip.with_subclip(0, duration)
            final_video  = video_clip.with_audio(AudioFileClip(COMBINED_AUDIO_WAV))
            final_video.write_videofile(
                FINAL_VIDEO_MP4, codec="libx264", audio_codec="aac"
            )
            print(f"Done! Output: {FINAL_VIDEO_MP4}")
