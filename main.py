import asyncio
import json
import os
import re
import subprocess
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Literal

import edge_tts
from google import genai
from google.genai import types
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
from huggingface_hub import InferenceClient
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
from pydantic import BaseModel, Field

GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
HF_TOKEN = os.environ["HF_TOKEN"]
CLIENT_ID = os.environ["CLIENT_ID"]
CLIENT_SECRET = os.environ["CLIENT_SECRET"]
REFRESH_TOKEN = os.environ["REFRESH_TOKEN"]

VOICE = "en-US-AndrewNeural"
FALLBACK_VOICES = [
    "en-US-AndrewNeural",
    "en-US-ChristopherNeural",
    "en-US-GuyNeural",
]
SPEECH_RATE = "+24%"
SPEECH_PITCH = "+0Hz"
HISTORY_FILE = "history.json"
FPS = 25

ROBLOX_NARRATOR = (
    "a blocky 3D Roblox avatar narrator with dark hair, a dark jacket and white shirt, "
    "expressive Roblox face and animated pose telling the story"
)

BeatCondition = Literal["narrator_reaction", "situation_action", "town_setting", "clue_closeup"]


class VisualBeat(BaseModel):
    condition_type: BeatCondition = Field(
        description=(
            "Match the exact situation in this half of the narration: "
            "'narrator_reaction' shows the blocky Roblox narrator speaking/reacting to the moment, "
            "'situation_action' shows blocky Roblox characters and townspeople acting out the condition, "
            "'town_setting' shows the 3D Roblox town street/plaza/buildings in that condition, "
            "'clue_closeup' shows a close-up of the key object or clue in 3D Roblox style."
        )
    )
    scene_condition: str = Field(
        description="What is happening right now in this beat (event, mood, action, mystery, discovery)."
    )
    visual_prompt: str = Field(
        description=(
            "Detailed 3D Roblox animation frame with blocky Roblox avatar characters, Brookhaven-style town, "
            "vibrant 3D lighting, no text or watermarks."
        )
    )


class Scene(BaseModel):
    narration: str = Field(description="Fast-paced spoken storytelling line (13-16 words).")
    beats: list[VisualBeat] = Field(
        description="2 distinct 3D Roblox visual beats matching the first half and second half of the narration."
    )


class ShortEpisodePlan(BaseModel):
    short_title: str = Field(
        description="Viral YouTube Shorts title starting strictly with 'In my town' and ending with #Shorts"
    )
    story_angle: str = Field(
        description="Short summary (10-15 words) of this story's unique premise, setting, and twist."
    )
    description: str = Field(description="SEO YouTube Shorts description for the story.")
    tags: list[str] = Field(description="12 relevant Roblox animation tags.")
    scenes: list[Scene] = Field(
        description="28 fast-paced scenes telling a complete 2.0 to 2.6 minute Roblox animation story starting with 'In my town,'."
    )


def load_history() -> list[dict]:
    if not os.path.exists(HISTORY_FILE):
        return []
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            return []
        normalized: list[dict] = []
        for item in data:
            if isinstance(item, str):
                normalized.append({"title": item, "angle": ""})
            elif isinstance(item, dict):
                normalized.append({
                    "title": str(item.get("title", "")),
                    "angle": str(item.get("angle", "")),
                })
        return normalized
    except Exception as e:
        print("History load warning:", e)
        return []


def save_history(history: list[dict]):
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history[-100:], f, indent=2)


def get_youtube_service():
    creds = Credentials(
        token=None,
        refresh_token=REFRESH_TOKEN,
        token_uri="https://oauth2.googleapis.com/token",
        client_id=CLIENT_ID,
        client_secret=CLIENT_SECRET,
    )
    return build("youtube", "v3", credentials=creds)


def fetch_trending_roblox_topics(youtube) -> list[str]:
    try:
        week_ago = (datetime.now(timezone.utc) - timedelta(days=14)).isoformat()
        req = youtube.search().list(
            part="snippet",
            q="Roblox animation story in my town",
            type="video",
            order="viewCount",
            publishedAfter=week_ago,
            maxResults=8,
        )
        res = req.execute()
        return [item["snippet"]["title"] for item in res.get("items", [])]
    except Exception as e:
        print("Topic search fallback:", e)
        return [
            "In my town everyone has a secret Roblox power",
            "In my town nobody goes outside after midnight",
        ]


def _normalize_title_key(title: str) -> str:
    cleaned = re.sub(r"#shorts\b", "", title.lower())
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def generate_short_script(trending_titles: list[str], past_entries: list[dict]) -> ShortEpisodePlan:
    client = genai.Client(api_key=GEMINI_API_KEY)
    recent_history = past_entries[-50:]
    past_titles = [e["title"] for e in recent_history if e.get("title")]
    past_angles = [e["angle"] for e in recent_history if e.get("angle")]
    seen_title_keys = {_normalize_title_key(t) for t in past_titles if t}

    prompt = f"""
    You are a viral Roblox animation YouTube Shorts storyteller.
    Trending Roblox video titles right now: {json.dumps(trending_titles)}
    Previously used titles (DO NOT REPEAT OR REPHRASE THESE): {json.dumps(past_titles)}
    Previously used story angles/plots (DO NOT REUSE THESE CONCEPTS, TWISTS, OR MAIN GIMMICKS): {json.dumps(past_angles)}

    Create a completely fresh, original 2.0 to 2.6 minute 3D Roblox animation Short with a new premise and new twist.
    STRICT RULES:
    1. `short_title` MUST start with the exact words: "In my town" and include #Shorts at the end.
    2. `short_title` MUST be substantially different in wording and plot from every title in the forbidden list above.
    3. Scene 1's `narration` MUST start with: "In my town,"
    4. Write exactly 28 scenes in `scenes`. Each scene's `narration` MUST be 13-16 words (around 370-430 words total across all 28 scenes) so total runtime lands around 125-158 seconds (2.1-2.6 minutes).
    5. Every scene MUST have 2 `beats` matching the first half and second half of that scene's narration.
    6. Every `visual_prompt` MUST be 3D Roblox animation style with blocky Roblox avatar characters, Brookhaven-style town buildings, roads, parks, and dramatic 3D game/animation lighting.
    7. Regularly show the blocky Roblox narrator reacting/speaking alongside townspeople, town center landmarks, and close-up clues matching the exact situation in the narration.
    8. Never put text, captions, or letters inside any `visual_prompt`.
    """

    models_to_try = ["gemini-3.5-flash-lite", "gemini-2.5-flash-lite"]
    last_err = None

    for model_name in models_to_try:
        for attempt in range(4):
            try:
                extra_avoid = ""
                if attempt > 0 and past_titles:
                    extra_avoid = (
                        f"\nIMPORTANT: Your previous attempt was too similar to an existing topic. "
                        f"Pick a completely different central mystery/event than: {json.dumps(past_titles[-10:])}."
                    )
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt + extra_avoid,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=ShortEpisodePlan,
                        temperature=0.95,
                    ),
                )
                plan = ShortEpisodePlan.model_validate_json(response.text)
                key = _normalize_title_key(plan.short_title)
                if key in seen_title_keys and attempt < 3:
                    print(f"Duplicate title detected ('{plan.short_title}'), regenerating...")
                    continue
                return plan
            except Exception as e:
                last_err = e
                err_str = str(e)
                if "503" in err_str or "UNAVAILABLE" in err_str or "429" in err_str:
                    wait_sec = 5 * (attempt + 1)
                    print(f"Gemini {model_name} busy ({err_str[:60]}), retrying in {wait_sec}s...")
                    time.sleep(wait_sec)
                else:
                    raise

    raise last_err


def _format_srt_ts(seconds: float) -> str:
    ms = max(int(round(seconds * 1000)), 0)
    hours = ms // 3_600_000
    rem = ms % 3_600_000
    minutes = rem // 60_000
    rem %= 60_000
    secs = rem // 1000
    millis = rem % 1000
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _build_3word_srt_fallback(text: str, duration_sec: float) -> str:
    words = [w for w in re.sub(r"\s+", " ", text).strip().split(" ") if w]
    if not words:
        return f"1\n00:00:00,000 --> {_format_srt_ts(max(duration_sec, 1.0))}\nSTORY\n"

    chunks = [" ".join(words[i : i + 3]).upper() for i in range(0, len(words), 3)]
    step = max(duration_sec, 1.5) / len(chunks)
    blocks = []
    for idx, chunk in enumerate(chunks):
        start_s = idx * step
        end_s = max((idx + 1) * step - 0.04, start_s + 0.2)
        blocks.append(f"{idx + 1}\n{_format_srt_ts(start_s)} --> {_format_srt_ts(end_s)}\n{chunk}\n")
    return "\n".join(blocks)


def _build_short_cues_from_words(word_events: list[tuple[float, float, str]], chunk_size: int = 3) -> str:
    if not word_events:
        return ""
    blocks = []
    idx = 1
    for i in range(0, len(word_events), chunk_size):
        chunk = word_events[i : i + chunk_size]
        start_s = chunk[0][0]
        end_s = max(chunk[-1][1], start_s + 0.22)
        if i + chunk_size < len(word_events):
            next_start = word_events[i + chunk_size][0]
            if next_start > end_s:
                end_s = min(next_start, end_s + 0.08)
        words = " ".join(w.strip() for _, _, w in chunk if w.strip()).upper()
        if not words:
            continue
        blocks.append(f"{idx}\n{_format_srt_ts(start_s)} --> {_format_srt_ts(end_s)}\n{words}\n")
        idx += 1
    return "\n".join(blocks)


def get_audio_duration(mp3_path: str) -> float:
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", mp3_path,
    ]
    out = subprocess.check_output(cmd).decode().strip()
    return max(float(out), 1.5)


async def generate_tts(text: str, mp3_path: str, srt_path: str):
    voices_to_try = [VOICE] + [v for v in FALLBACK_VOICES if v != VOICE]
    last_err = None

    for voice_name in voices_to_try:
        for attempt in range(3):
            word_events: list[tuple[float, float, str]] = []
            try:
                communicate = edge_tts.Communicate(
                    text,
                    voice_name,
                    rate=SPEECH_RATE,
                    pitch=SPEECH_PITCH,
                )
                with open(mp3_path, "wb") as f:
                    async for chunk in communicate.stream():
                        if chunk["type"] == "audio":
                            f.write(chunk["data"])
                        elif chunk["type"] == "WordBoundary":
                            start_s = chunk.get("offset", 0) / 10_000_000.0
                            dur_s = chunk.get("duration", 2_000_000) / 10_000_000.0
                            word_text = chunk.get("text", "")
                            if word_text:
                                word_events.append((start_s, start_s + dur_s, word_text))

                if os.path.exists(mp3_path) and os.path.getsize(mp3_path) > 1000:
                    srt_text = _build_short_cues_from_words(word_events, chunk_size=3).strip()
                    if not srt_text:
                        dur = get_audio_duration(mp3_path)
                        srt_text = _build_3word_srt_fallback(text, dur).strip()
                    with open(srt_path, "w", encoding="utf-8") as f:
                        f.write(srt_text + "\n")
                    return
                raise RuntimeError("Empty audio output from edge-tts")
            except Exception as e:
                last_err = e
                wait_sec = 2 * (attempt + 1)
                print(f"TTS failed ({voice_name}, try {attempt + 1}): {e} — retrying in {wait_sec}s...")
                await asyncio.sleep(wait_sec)

    raise RuntimeError(f"All TTS attempts failed: {last_err}")


def _finalize_crisp_image(raw_path: str, out_path: str, width: int, height: int, condition_type: BeatCondition):
    with Image.open(raw_path) as im:
        rgb = im.convert("RGB")
        if rgb.width < 512 or rgb.height < 512:
            raise ValueError(f"Image resolution too small ({rgb.width}x{rgb.height})")

        fitted = rgb.resize((width, height), Image.Resampling.LANCZOS)
        fitted = fitted.filter(ImageFilter.UnsharpMask(radius=1.0, percent=115, threshold=2))

        if condition_type == "clue_closeup":
            fitted = ImageEnhance.Contrast(fitted).enhance(1.16)
            fitted = ImageEnhance.Color(fitted).enhance(1.18)
        elif condition_type == "narrator_reaction":
            fitted = ImageEnhance.Contrast(fitted).enhance(1.08)

        fitted.save(out_path, "PNG", optimize=True)


def _draw_roblox_fallback_scene(out_path: str, width: int, height: int, seed_idx: int):
    # Blocky 3D Roblox-style fallback scene if external image APIs fail
    canvas_w, canvas_h = width * 2, height * 2
    img = Image.new("RGB", (canvas_w, canvas_h), color=(54, 124, 212))
    draw = ImageDraw.Draw(img)

    # Roblox sky & blocky sun
    draw.rectangle([(0, 0), (canvas_w, int(canvas_h * 0.56))], fill=(66, 142, 232))
    sx = int(canvas_w * 0.78)
    sy = int(canvas_h * 0.14)
    draw.rectangle([(sx - 90, sy - 90), (sx + 90, sy + 90)], fill=(255, 224, 72))

    # Blocky town buildings
    b_colors = [(224, 88, 76), (82, 168, 232), (242, 186, 66), (156, 104, 214)]
    for b in range(4):
        x0 = int(canvas_w * (0.04 + b * 0.24))
        x1 = x0 + int(canvas_w * 0.20)
        y0 = int(canvas_h * (0.34 + ((b + seed_idx) % 2) * 0.03))
        y1 = int(canvas_h * 0.56)
        draw.rectangle([(x0, y0), (x1, y1)], fill=b_colors[(b + seed_idx) % len(b_colors)])
        draw.rectangle([(x0 + 24, y0 + 36), (x0 + 74, y0 + 86)], fill=(220, 245, 255))

    # Roblox baseplate grass & road
    draw.rectangle([(0, int(canvas_h * 0.56)), (canvas_w, canvas_h)], fill=(75, 168, 86))
    draw.rectangle([(0, int(canvas_h * 0.64)), (canvas_w, int(canvas_h * 0.80))], fill=(58, 62, 74))

    # Blocky Roblox character
    cx = int(canvas_w * 0.36)
    cy = int(canvas_h * 0.50)
    draw.rectangle([(cx - 56, cy - 64), (cx + 56, cy + 48)], fill=(255, 206, 138))
    draw.rectangle([(cx - 72, cy + 48), (cx + 72, cy + 196)], fill=(48, 128, 228))
    draw.rectangle([(cx - 122, cy + 54), (cx - 76, cy + 186)], fill=(255, 206, 138))
    draw.rectangle([(cx + 76, cy + 54), (cx + 122, cy + 186)], fill=(255, 206, 138))
    draw.rectangle([(cx - 68, cy + 196), (cx - 4, cy + 320)], fill=(54, 62, 84))
    draw.rectangle([(cx + 4, cy + 196), (cx + 68, cy + 320)], fill=(54, 62, 84))

    final_img = img.resize((width, height), Image.Resampling.LANCZOS)
    final_img.save(out_path, "PNG", optimize=True)


def _generate_via_pollinations(
    prompt: str, out_path: str, width: int, height: int, seed: int, condition_type: BeatCondition
) -> bool:
    try:
        encoded = urllib.parse.quote(prompt)
        gen_w, gen_h = 768, 1344
        url = f"https://image.pollinations.ai/prompt/{encoded}?width={gen_w}&height={gen_h}&seed={seed}&nologo=true"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        tmp_path = f"{out_path}.raw"
        with urllib.request.urlopen(req, timeout=40) as resp:
            data = resp.read()
        if len(data) < 8000:
            return False
        with open(tmp_path, "wb") as f:
            f.write(data)
        _finalize_crisp_image(tmp_path, out_path, width, height, condition_type)
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        return True
    except Exception as e:
        print(f"Pollinations image failed: {e}")
        return False


def generate_beat_image(
    hf_client: InferenceClient,
    beat: VisualBeat,
    out_path: str,
    width: int,
    height: int,
    seed_idx: int,
):
    condition_framing = {
        "narrator_reaction": (
            f"medium shot of {ROBLOX_NARRATOR} reacting with expressive emotion while {beat.scene_condition}"
        ),
        "situation_action": (
            f"dynamic 3D Roblox scene showing {ROBLOX_NARRATOR} and blocky Roblox townspeople during {beat.scene_condition}"
        ),
        "town_setting": (
            f"wide 3D Roblox Brookhaven town view showing streets, houses, shops, and {ROBLOX_NARRATOR} during {beat.scene_condition}"
        ),
        "clue_closeup": (
            f"close-up 3D Roblox shot focusing on the key clue or object tied to {beat.scene_condition}, held or spotted by {ROBLOX_NARRATOR}"
        ),
    }[beat.condition_type]

    full_prompt = (
        f"3D Roblox animation movie frame, {condition_framing}, {beat.visual_prompt}, "
        "blocky Roblox avatar characters, Brookhaven town aesthetic, bright 3D game lighting, crisp detail, "
        "no text, no captions, no watermarks"
    )
    image_models = [
        "black-forest-labs/FLUX.1-schnell",
        "stabilityai/sdxl-turbo",
    ]

    generated = False
    for model_name in image_models:
        for attempt in range(2):
            tmp_hf = f"{out_path}.hf.png"
            try:
                img = hf_client.text_to_image(
                    full_prompt,
                    model=model_name,
                    width=768,
                    height=1344,
                )
                img.save(tmp_hf)
                _finalize_crisp_image(tmp_hf, out_path, width, height, beat.condition_type)
                if os.path.exists(tmp_hf):
                    os.remove(tmp_hf)
                generated = True
                break
            except Exception as e:
                if os.path.exists(tmp_hf):
                    os.remove(tmp_hf)
                print(f"HF attempt failed ({model_name}, try {attempt + 1}): {e}")
                time.sleep(2 * (attempt + 1))
        if generated:
            break

    if not generated and _generate_via_pollinations(
        full_prompt, out_path, width, height, seed=3000 + seed_idx * 43, condition_type=beat.condition_type
    ):
        generated = True

    if not generated:
        print(f"WARNING: Image providers failed for {out_path}; drawing Roblox scene fallback.")
        _draw_roblox_fallback_scene(out_path, width, height, seed_idx)


def _get_beat_motion_expr(condition_type: BeatCondition, beat_idx: int, frames: int) -> str:
    f_denom = max(frames - 1, 1)
    if condition_type == "clue_closeup":
        return f"zoom='1.04+0.12*(on/{f_denom})':x='iw/2-(iw/zoom/2)':y='ih*0.44-(ih/zoom*0.44)'"
    if condition_type == "narrator_reaction":
        if beat_idx % 2 == 0:
            return f"zoom='1.03+0.10*(on/{f_denom})':x='iw/2-(iw/zoom/2)':y='ih*0.38-(ih/zoom*0.38)'"
        return f"zoom='1.12':x='(iw-iw/zoom)*(0.2+0.6*(on/{f_denom}))':y='ih*0.38-(ih/zoom*0.38)'"
    if condition_type == "town_setting":
        if beat_idx % 2 == 0:
            return f"zoom='1.12':x='(iw-iw/zoom)*(on/{f_denom})':y='(ih-ih/zoom)/2'"
        return f"zoom='1.15-0.10*(on/{f_denom})':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
    return f"zoom='1.12':x='(iw-iw/zoom)*(1-on/{f_denom})':y='(ih-ih/zoom)*(0.72-0.22*(on/{f_denom}))'"


def _slice_srt_for_window(src_srt: str, dst_srt: str, start_s: float, end_s: float):
    if not os.path.exists(src_srt):
        return
    with open(src_srt, "r", encoding="utf-8") as f:
        raw = f.read()

    pattern = re.compile(
        r"(\d+)\s*\n(\d{2}):(\d{2}):(\d{2}),(\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2}),(\d{3})\s*\n(.*?)(?=\n\s*\n|\Z)",
        re.DOTALL,
    )

    def to_sec(h, m, s, ms):
        return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0

    blocks = []
    cue_num = 1
    for match in pattern.finditer(raw):
        c_start = to_sec(match.group(2), match.group(3), match.group(4), match.group(5))
        c_end = to_sec(match.group(6), match.group(7), match.group(8), match.group(9))
        text = match.group(10).strip()
        if not text or c_end <= start_s or c_start >= end_s:
            continue
        rel_start = max(c_start - start_s, 0.0)
        rel_end = min(c_end - start_s, max(end_s - start_s, 0.1))
        if rel_end - rel_start < 0.12:
            rel_end = min(rel_start + 0.18, max(end_s - start_s, rel_start + 0.18))
        blocks.append(f"{cue_num}\n{_format_srt_ts(rel_start)} --> {_format_srt_ts(rel_end)}\n{text}\n")
        cue_num += 1

    with open(dst_srt, "w", encoding="utf-8") as f:
        f.write("\n".join(blocks) + ("\n" if blocks else ""))


def _trim_audio_segment(src_mp3: str, dst_mp3: str, start_s: float, duration_s: float):
    cmd = [
        "ffmpeg", "-y", "-ss", f"{start_s:.3f}", "-t", f"{duration_s:.3f}",
        "-i", src_mp3, "-c:a", "aac", "-b:a", "128k", dst_mp3,
    ]

def build_beat_clip(
    img_path: str,
    seg_mp3_path: str,
    seg_srt_path: str,
    clip_path: str,
    width: int,
    height: int,
    condition_type: BeatCondition,
    beat_idx: int,
):
    dur = get_audio_duration(seg_mp3_path)
    frames = max(int(round(dur * FPS)), FPS)
    zoom_expr = _get_beat_motion_expr(condition_type, beat_idx, frames)

    style = (
        "FontName=DejaVu Sans,FontSize=12,Bold=1,"
        "PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BackColour=&H99000000,"
        "BorderStyle=1,Outline=2,Shadow=1,Alignment=2,MarginV=140"
    )
    has_subs = os.path.exists(seg_srt_path) and os.path.getsize(seg_srt_path) > 10
    vf_base = f"scale={width*2}:{height*2},zoompan={zoom_expr}:d={frames}:s={width}x{height}:fps={FPS},format=yuv420p"
    vf_with_subs = f"{vf_base},subtitles=filename='{seg_srt_path}':force_style='{style}'" if has_subs else vf_base

    cmd = [
        "ffmpeg", "-y", "-loop", "1", "-i", img_path, "-i", seg_mp3_path,
        "-vf", vf_with_subs, "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k", "-t", f"{dur:.3f}", clip_path,
    ]
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError:
        fallback_cmd = [
            "ffmpeg", "-y", "-loop", "1", "-i", img_path, "-i", seg_mp3_path,
            "-vf", vf_base, "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-t", f"{dur:.3f}", clip_path,
        ]
        subprocess.run(fallback_cmd, check=True)


def concat_clips(clip_paths: list[str], output_mp4: str, max_seconds: float = 162.0):
    list_file = f"{output_mp4}.txt"
    with open(list_file, "w", encoding="utf-8") as f:
        for p in clip_paths:
            f.write(f"file '{os.path.abspath(p)}'\n")
    cmd = [
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", list_file,
        "-t", str(max_seconds),
        "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", output_mp4,
    ]
    subprocess.run(cmd, check=True)


def upload_video(youtube, video_path: str, title: str, description: str, tags: list[str]):
    body = {
        "snippet": {
            "title": title[:100],
            "description": description,
            "tags": tags,
            "categoryId": "20",
        },
        "status": {
            "privacyStatus": "public",
            "selfDeclaredMadeForKids": False,
            "containsSyntheticMedia": True,
        },
    }
    media = MediaFileUpload(video_path, chunksize=5 * 1024 * 1024, resumable=True)
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
    response = None
    while response is None:
        _, response = request.next_chunk()
    video_id = response["id"]
    print(f"Uploaded Short: {title} -> https://youtu.be/{video_id}")
    return video_id


async def build_daily_short(scenes: list[Scene], hf_client: InferenceClient, out_mp4: str):
    os.makedirs("work", exist_ok=True)
    width, height = 720, 1280
    clips = []
    beat_counter = 0

    for i, scene in enumerate(scenes):
        full_mp3 = f"work/scene_{i}_full.mp3"
        full_srt = f"work/scene_{i}_full.srt"
        await generate_tts(scene.narration, full_mp3, full_srt)
        total_dur = get_audio_duration(full_mp3)

        beats = scene.beats[:2] if scene.beats else []
        while len(beats) < 2:
            beats.append(
                VisualBeat(
                    condition_type="narrator_reaction",
                    scene_condition=scene.narration,
                    visual_prompt=f"{ROBLOX_NARRATOR} in the 3D Roblox town while {scene.narration}",
                )
            )

        half_dur = max(total_dur / 2.0, 0.8)
        windows = [(0.0, half_dur), (half_dur, total_dur)]

        for b_idx, (beat, (w_start, w_end)) in enumerate(zip(beats, windows)):
            seg_dur = max(w_end - w_start, 0.6)
            seg_mp3 = f"work/beat_{i}_{b_idx}.aac"
            seg_srt = f"work/beat_{i}_{b_idx}.srt"
            png = f"work/beat_{i}_{b_idx}.png"
            mp4 = f"work/beat_{i}_{b_idx}.mp4"

            _trim_audio_segment(full_mp3, seg_mp3, w_start, seg_dur)
            _slice_srt_for_window(full_srt, seg_srt, w_start, w_end)
            generate_beat_image(hf_client, beat, png, width, height, seed_idx=beat_counter)
            build_beat_clip(png, seg_mp3, seg_srt, mp4, width, height, beat.condition_type, beat_counter)
            clips.append(mp4)
            beat_counter += 1

        await asyncio.sleep(0.5)

    concat_clips(clips, out_mp4, max_seconds=162.0)


async def main():
    history = load_history()
    youtube = get_youtube_service()
    hf_client = InferenceClient(token=HF_TOKEN)

    trending = fetch_trending_roblox_topics(youtube)
    plan = generate_short_script(trending, history)
    print("Generated Daily Short:", plan.short_title)

    await build_daily_short(plan.scenes, hf_client, "short_today.mp4")

    short_desc = f"{plan.description}\n\n#Shorts #Roblox #RobloxStory #InMyTown"
    upload_video(
        youtube,
        "short_today.mp4",
        plan.short_title,
        short_desc,
        plan.tags + ["Shorts"],
    )

    history.append({"title": plan.short_title, "angle": plan.story_angle})
    save_history(history)
    print("Updated history.json with new topic. Make sure your GitHub workflow commits history.json!")


if __name__ == "__main__":
    asyncio.run(main())
                 
    subprocess.run(cmd, check=True)
