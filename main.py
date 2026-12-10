import asyncio
import base64
import json
import os
import re
import shutil
import subprocess
import time
import urllib.error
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
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps
from pydantic import BaseModel, Field

GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
HF_TOKEN = os.environ["HF_TOKEN"]
CLIENT_ID = os.environ["CLIENT_ID"]
CLIENT_SECRET = os.environ["CLIENT_SECRET"]
REFRESH_TOKEN = os.environ["REFRESH_TOKEN"]
# Optional: free Cloudflare Workers AI image generation (10,000 free neurons per day)
CF_ACCOUNT_ID = os.environ.get("CF_ACCOUNT_ID", "").strip()
CF_API_TOKEN = os.environ.get("CF_API_TOKEN", "").strip()
# Extra Cloudflare accounts: CF_ACCOUNT_ID + CF_API_TOKEN is the primary one, then
# CF_ACCOUNT_ID1 + CF_API_TOKEN1, and so on up to 3. When one hits its daily limit, the next is used.
CF_ACCOUNTS: list[dict] = []
for _suffix in ("", "1", "2", "3"):
    _acc = os.environ.get(f"CF_ACCOUNT_ID{_suffix}", "").strip()
    _tok = os.environ.get(f"CF_API_TOKEN{_suffix}", "").strip()
    if _acc and _tok:
        CF_ACCOUNTS.append(
            {"label": f"Cloudflare account #{len(CF_ACCOUNTS) + 1}", "id": _acc, "token": _tok, "disabled": False}
        )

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

# Hard limits for the finished Short
NUM_SCENES = 28
MIN_TOTAL_SEC = 120.0
MAX_TOTAL_SEC = 162.0
# Script word-count window (wider than the 420-500 target so we do not retry too often;
# the real gate is the measured audio length)
MIN_WORDS_TOTAL = 400
MAX_WORDS_TOTAL = 540
# Narration length we aim for when adjusting the speech speed (middle-low part of 120-162 s)
TARGET_SEC = 132.0
MIN_RATE_PCT = -8
MAX_RATE_PCT = 32
# If more than this many images fall back to the plain PIL drawing, stop before uploading
MAX_FALLBACK_IMAGES = 6
# Images reused from earlier beats when every provider fails; too many makes the video repetitive
MAX_REUSED_IMAGES = 24

# Look of the sample video: fast cuts (about 1.5 s per shot) and one caption word at a time
BEATS_PER_SCENE = 3
CAPTION_WORDS = 1
CAPTION_UPPERCASE = False
CAPTION_FONT_SIZE = 64
CAPTION_MARGIN_V = 380  # pixels from the bottom edge (puts the word about 2/3 of the way down)
OPENERS = ("In my town", "In my world")

# Art direction goes FIRST in every prompt (SDXL-Turbo only reads the first ~77 tokens).
# Describe what we want; image models ignore or even misread "no X" phrases.
STYLE_PREFIX = (
    "3D game screenshot, Roblox style: blocky characters with cube heads, simple faces, "
    "glossy plastic materials, rich game-engine lighting and shadows"
)

# Same narrator description in every prompt keeps the character looking consistent
ROBLOX_AVATAR = (
    "a blocky Roblox avatar with a cube-shaped head and classic simple face, "
    "wearing a dark hoodie and blue jeans"
)

# Words that push image models away from the Roblox look
BAD_STYLE_WORDS = re.compile(
    r"\b(photorealistic|photo-realistic|hyperrealistic|realistic|photograph|photo|"
    r"anime|manga|pixar|disney|cinematic|portrait|8k|4k)\b",
    re.IGNORECASE,
)

HF_STATE = {"disabled": False}
CF_STATE = {"disabled": False}
POLL_STATE = {"disabled": False}
IMAGE_STATS = {"cloudflare": 0, "hf": 0, "pollinations": 0, "reused": 0, "fallback": 0}
GENERATED_IMAGES: list[tuple[str, str]] = []  # (path, condition_type) of images made this run

BeatCondition = Literal["narrator_reaction", "situation_action", "town_setting", "clue_closeup"]
CameraAngle = Literal[
    "extreme_closeup", "low_angle", "first_person", "wide_establishing", "over_the_shoulder", "medium"
]

CAMERA_TEXT = {
    "extreme_closeup": "extreme close-up with shallow depth of field",
    "low_angle": "dramatic low-angle shot looking up",
    "first_person": "first-person view with the character's own blocky arms in the foreground",
    "wide_establishing": "wide establishing shot",
    "over_the_shoulder": "over-the-shoulder shot",
    "medium": "medium shot",
}


class Character(BaseModel):
    name: str = Field(description="Short first name such as Mikey, or a role such as The King.")
    look: str = Field(
        description=(
            "Fixed look of this blocky Roblox character: hair color and style, outfit colors, "
            "one unique feature or accessory. Reused in every picture, so keep it short and concrete."
        )
    )


class VisualBeat(BaseModel):
    condition_type: BeatCondition = Field(
        description=(
            "Match the exact situation in this part of the narration: "
            "'narrator_reaction' shows a character reacting to the moment, "
            "'situation_action' shows characters acting out the situation, "
            "'town_setting' shows the location itself in that situation, "
            "'clue_closeup' shows a close-up of the key object or clue."
        )
    )
    camera: CameraAngle = Field(description="Camera angle for this shot. Vary it from shot to shot.")
    characters_in_shot: list[str] = Field(
        description="Exact names (from `characters`) of who is visible; [] for an empty place or an object."
    )
    scene_condition: str = Field(
        description="What is happening right now in this beat (event, mood, action, mystery, discovery)."
    )
    visual_prompt: str = Field(
        description=(
            "Plainly describe only this one moment: the action, the mood, the lighting and small details. "
            "Do not describe the characters' looks. Do not mention art style, realism, photos or anime; "
            "the Roblox style is added automatically. No text or letters in the picture."
        )
    )


class Scene(BaseModel):
    narration: str = Field(description="Fast-paced spoken storytelling line (15-18 words).")
    beats: list[VisualBeat] = Field(
        description=f"{BEATS_PER_SCENE} distinct visual beats, in order, matching consecutive parts of the narration."
    )


class ShortEpisodePlan(BaseModel):
    short_title: str = Field(
        description=(
            "Viral YouTube Shorts title starting strictly with 'In my town' or 'In my world' "
            "and ending with #Shorts"
        )
    )
    story_angle: str = Field(
        description="Short summary (10-15 words) of this story's unique premise, setting, and twist."
    )
    world_setting: str = Field(
        description=(
            "One sentence describing the single main location with its colors, weather and mood, "
            "reused in every picture, e.g. 'snowy blocky village covered in white spider webs, pale blue sky'."
        )
    )
    characters: list[Character] = Field(
        description="3 to 5 recurring named characters. The first one is the narrator ('I')."
    )
    description: str = Field(description="SEO YouTube Shorts description for the story.")
    tags: list[str] = Field(description="12 relevant Roblox animation tags.")
    scenes: list[Scene] = Field(
        description="28 fast-paced scenes telling a complete 2.0 to 2.6 minute story, opening with the title's opening words."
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
        two_weeks_ago = (datetime.now(timezone.utc) - timedelta(days=14)).isoformat()
        req = youtube.search().list(
            part="snippet",
            q="Roblox animation story in my town",
            type="video",
            order="viewCount",
            publishedAfter=two_weeks_ago,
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


def _word_count(text: str) -> int:
    return len([w for w in text.split() if w])


def safe_title(title: str) -> str:
    """Return a title that ends with #Shorts and fits YouTube's 100 character limit."""
    t = re.sub(r"\s+", " ", title).strip()
    t = re.sub(r"\s*#shorts\s*$", "", t, flags=re.IGNORECASE).strip()
    max_text = 100 - len(" #Shorts")
    if len(t) > max_text:
        t = t[:max_text].rsplit(" ", 1)[0].rstrip(" ,.-:;!?")
    return f"{t} #Shorts"


def _matching_opener(text: str) -> str | None:
    low = text.strip().lower()
    for opener in OPENERS:
        if low.startswith(opener.lower()):
            return opener
    return None


def repair_plan(plan: ShortEpisodePlan) -> ShortEpisodePlan:
    """Fix small, safe problems automatically (capitalisation, #Shorts suffix, opener, extra scenes)."""
    title = plan.short_title.strip()
    opener = _matching_opener(title)
    if opener:
        title = opener + title[len(opener):]
    plan.short_title = safe_title(title)
    opener = opener or OPENERS[0]

    plan.scenes = plan.scenes[:NUM_SCENES]
    if plan.scenes:
        first = plan.scenes[0].narration.strip()
        low = first.lower()
        matched = next((o for o in OPENERS if low.startswith(o.lower() + ",")), None)
        if matched:
            first = opener + "," + first[len(matched) + 1:]
        else:
            first = f"{opener}, " + (first[:1].lower() + first[1:] if first else "")
        plan.scenes[0].narration = first.strip()
    return plan


def validate_plan(plan: ShortEpisodePlan) -> list[str]:
    problems: list[str] = []
    if not any(plan.short_title.startswith(o) for o in OPENERS):
        problems.append('the title must start with "In my town" or "In my world"')
    if len(plan.scenes) != NUM_SCENES:
        problems.append(f"write exactly {NUM_SCENES} scenes (you wrote {len(plan.scenes)})")
    total = sum(_word_count(s.narration) for s in plan.scenes)
    if not MIN_WORDS_TOTAL <= total <= MAX_WORDS_TOTAL:
        problems.append(
            f"the narration totals {total} words; it must total about 420-500 words (15-18 per scene)"
        )
    if len(plan.characters) < 2:
        problems.append("define 3 to 5 named recurring characters with a fixed look each")
    if not plan.world_setting.strip():
        problems.append("fill in world_setting")
    return problems


def generate_short_script(
    trending_titles: list[str], past_entries: list[dict], notes: str = ""
) -> ShortEpisodePlan:
    client = genai.Client(api_key=GEMINI_API_KEY)
    recent_history = past_entries[-50:]
    past_titles = [e["title"] for e in recent_history if e.get("title")]
    past_angles = [e["angle"] for e in recent_history if e.get("angle")]
    seen_title_keys = {_normalize_title_key(t) for t in past_titles if t}

    prompt = f"""
    You are a viral 3D Roblox animation YouTube Shorts storyteller.
    Trending Roblox video titles right now: {json.dumps(trending_titles)}
    Previously used titles (DO NOT REPEAT OR REPHRASE THESE): {json.dumps(past_titles)}
    Previously used story angles/plots (DO NOT REUSE THESE CONCEPTS, TWISTS, OR MAIN GIMMICKS): {json.dumps(past_angles)}

    Create a completely fresh, original 2.0 to 2.6 minute Roblox animation Short in the viral "In my town" / "In my world" style:
    a bold, fantastical rule of the world (for example: everyone slowly grows extra spider legs and a crowned king rules the town)
    that gets worse and worse, with a twist near the end and a cliffhanger final line.
    STORY STYLE: narrate in first person as the narrator ("I"). Use 3 to 5 recurring named characters (the first is the narrator,
    then a friend, a rival, a boss or king) and say their names often. Keep everything in ONE main location described in `world_setting`.
    Use short punchy sentences, high stakes and surprises.
    STRICT RULES:
    1. `short_title` MUST start with the exact words "In my town" OR "In my world" and include #Shorts at the end. Keep it under 90 characters.
    2. `short_title` MUST be substantially different in wording and plot from every title in the forbidden list above.
    3. Scene 1's `narration` MUST start with the same opening words as the title followed by a comma: "In my town," or "In my world,".
    4. Write exactly 28 scenes in `scenes`. Each scene's `narration` MUST be 15-18 words (around 420-500 words total across all 28 scenes) so total runtime lands around 125-158 seconds.
    5. Every scene MUST have exactly {BEATS_PER_SCENE} `beats`, in order, matching consecutive parts of that scene's narration. Each beat is ONE clear moment. Vary `camera` from shot to shot (close-ups, low angles, first-person, wide shots).
    6. In `characters`, give each character a fixed `look` (hair color and style, outfit colors, one unique feature). In every beat list who is visible in `characters_in_shot` using the exact names. Never redescribe a character's look inside `visual_prompt`.
    7. Every `visual_prompt` must plainly describe only what is happening: the action, the mood, the lighting (it changes with the story, for example warm sunset, dark night, glowing danger) and small details. Do NOT mention art styles, photos, realism, anime or cinema; the Roblox art style is added automatically.
    8. Never put text, captions, or letters inside any `visual_prompt`.
    """

    models_to_try = ["gemini-3.5-flash-lite", "gemini-3.5-flash"]
    last_err: Exception | None = None
    last_problems: list[str] = []
    feedback = notes

    for model_name in models_to_try:
        for attempt in range(4):
            try:
                extra = f"\nIMPORTANT FIXES FROM THE LAST ATTEMPT: {feedback}" if feedback else ""
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt + extra,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=ShortEpisodePlan,
                        temperature=0.95,
                        max_output_tokens=60000,
                    ),
                )
                plan = repair_plan(ShortEpisodePlan.model_validate_json(response.text))
            except ValueError as e:
                # Malformed or incomplete JSON from the model: just try again
                last_err = e
                feedback = "Return complete, valid JSON that matches the schema exactly."
                print(f"Gemini {model_name} returned unusable JSON, retrying...")
                continue
            except Exception as e:
                last_err = e
                err_str = str(e)
                if "404" in err_str or "NOT_FOUND" in err_str:
                    print(f"Model {model_name} not available, trying the next model.")
                    break
                if "503" in err_str or "UNAVAILABLE" in err_str or "429" in err_str:
                    wait_sec = 5 * (attempt + 1)
                    print(f"Gemini {model_name} busy ({err_str[:60]}), retrying in {wait_sec}s...")
                    time.sleep(wait_sec)
                    continue
                raise

            problems = validate_plan(plan)
            if _normalize_title_key(plan.short_title) in seen_title_keys:
                problems.append("the title repeats an old one; choose a completely different story")
            if not problems:
                return plan
            last_problems = problems
            feedback = "; ".join(problems)
            if past_titles:
                feedback += f". Avoid the central mystery of: {json.dumps(past_titles[-10:])}"
            print(f"Script rejected ({model_name}, try {attempt + 1}): {problems}")

    if last_problems:
        raise RuntimeError(f"Could not get a valid script. Last problems: {last_problems}")
    raise last_err or RuntimeError("Script generation failed")


def _format_srt_ts(seconds: float) -> str:
    ms = max(int(round(seconds * 1000)), 0)
    hours = ms // 3_600_000
    rem = ms % 3_600_000
    minutes = rem // 60_000
    rem %= 60_000
    secs = rem // 1000
    millis = rem % 1000
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _parse_srt_ts(text: str) -> float:
    m = re.match(r"\s*(\d+):(\d+):(\d+)[,.](\d+)", text)
    if not m:
        return 0.0
    h, mi, s, ms = m.groups()
    return int(h) * 3600 + int(mi) * 60 + int(s) + int(ms.ljust(3, "0")[:3]) / 1000.0


def _clean_caption_word(word: str) -> str:
    return re.sub(r"^[^\w]+|[^\w]+$", "", word.strip())


def _caption_text(words: list[str]) -> str:
    text = " ".join(words)
    return text.upper() if CAPTION_UPPERCASE else text


def _build_caption_srt_fallback(text: str, duration_sec: float) -> str:
    words = [w for w in (_clean_caption_word(x) for x in text.split()) if w]
    if not words:
        return f"1\n00:00:00,000 --> {_format_srt_ts(max(duration_sec, 1.0))}\nstory\n"

    chunks = [_caption_text(words[i : i + CAPTION_WORDS]) for i in range(0, len(words), CAPTION_WORDS)]
    step = max(duration_sec, 1.5) / len(chunks)
    blocks = []
    for idx, chunk in enumerate(chunks):
        start_s = idx * step
        end_s = max((idx + 1) * step - 0.04, start_s + 0.2)
        blocks.append(f"{idx + 1}\n{_format_srt_ts(start_s)} --> {_format_srt_ts(end_s)}\n{chunk}\n")
    return "\n".join(blocks)


def _build_short_cues_from_words(
    word_events: list[tuple[float, float, str]], chunk_size: int = CAPTION_WORDS
) -> str:
    cleaned = [(st, en, _clean_caption_word(w)) for st, en, w in word_events]
    cleaned = [c for c in cleaned if c[2]]
    if not cleaned:
        return ""
    blocks = []
    idx = 1
    for i in range(0, len(cleaned), chunk_size):
        chunk = cleaned[i : i + chunk_size]
        start_s = chunk[0][0]
        end_s = max(chunk[-1][1], start_s + 0.22)
        if i + chunk_size < len(cleaned):
            next_start = cleaned[i + chunk_size][0]
            gap = next_start - end_s
            if gap < 0:
                end_s = max(next_start, start_s + 0.12)
            elif gap < 0.3:
                end_s = next_start  # no flicker between words
            else:
                end_s += 0.08
        text = _caption_text([w for _, _, w in chunk])
        blocks.append(f"{idx}\n{_format_srt_ts(start_s)} --> {_format_srt_ts(end_s)}\n{text}\n")
        idx += 1
    return "\n".join(blocks)


def get_audio_duration(audio_path: str) -> float:
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", audio_path,
    ]
    out = subprocess.check_output(cmd).decode().strip()
    return max(float(out), 1.5)


def _make_communicate(text: str, voice_name: str, rate: str = SPEECH_RATE):
    # Newer edge-tts versions only send word timings if WordBoundary is requested.
    # Older versions do not accept the argument, so fall back without it.
    try:
        return edge_tts.Communicate(
            text, voice_name, rate=rate, pitch=SPEECH_PITCH, boundary="WordBoundary"
        )
    except TypeError:
        return edge_tts.Communicate(text, voice_name, rate=rate, pitch=SPEECH_PITCH)


async def generate_tts(text: str, mp3_path: str, srt_path: str, rate: str = SPEECH_RATE):
    voices_to_try = [VOICE] + [v for v in FALLBACK_VOICES if v != VOICE]
    last_err = None

    for voice_name in voices_to_try:
        for attempt in range(3):
            word_events: list[tuple[float, float, str]] = []
            try:
                communicate = _make_communicate(text, voice_name, rate)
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
                    srt_text = _build_short_cues_from_words(word_events).strip()
                    if not srt_text:
                        dur = get_audio_duration(mp3_path)
                        srt_text = _build_caption_srt_fallback(text, dur).strip()
                    with open(srt_path, "w", encoding="utf-8") as f:
                        f.write(srt_text + "\n")
                    return
                raise RuntimeError("Empty audio output from edge-tts")
            except Exception as e:
                last_err = e
                wait_sec = 2 * (attempt + 1)
                print(f"TTS failed ({voice_name}, try {attempt + 1}): {e} - retrying in {wait_sec}s...")
                await asyncio.sleep(wait_sec)

    raise RuntimeError(f"All TTS attempts failed: {last_err}")


def _finalize_crisp_image(raw_path: str, out_path: str, width: int, height: int, condition_type: BeatCondition):
    with Image.open(raw_path) as im:
        rgb = im.convert("RGB")
        if rgb.width < 512 or rgb.height < 512:
            raise ValueError(f"Image resolution too small ({rgb.width}x{rgb.height})")

        # Crop to fill instead of stretching, so blocky characters keep their proportions
        fitted = ImageOps.fit(rgb, (width, height), Image.Resampling.LANCZOS, centering=(0.5, 0.5))
        fitted = fitted.filter(ImageFilter.UnsharpMask(radius=1.0, percent=115, threshold=2))

        if condition_type == "clue_closeup":
            fitted = ImageEnhance.Contrast(fitted).enhance(1.16)
            fitted = ImageEnhance.Color(fitted).enhance(1.18)
        elif condition_type == "narrator_reaction":
            fitted = ImageEnhance.Contrast(fitted).enhance(1.08)

        fitted.save(out_path, "PNG", optimize=True)


def _draw_roblox_fallback_scene(out_path: str, width: int, height: int, seed_idx: int):
    canvas_w, canvas_h = width * 2, height * 2
    img = Image.new("RGB", (canvas_w, canvas_h), color=(54, 124, 212))
    draw = ImageDraw.Draw(img)

    draw.rectangle([(0, 0), (canvas_w, int(canvas_h * 0.56))], fill=(66, 142, 232))
    sx = int(canvas_w * 0.78)
    sy = int(canvas_h * 0.14)
    draw.rectangle([(sx - 90, sy - 90), (sx + 90, sy + 90)], fill=(255, 224, 72))

    b_colors = [(224, 88, 76), (82, 168, 232), (242, 186, 66), (156, 104, 214)]
    for b in range(4):
        x0 = int(canvas_w * (0.04 + b * 0.24))
        x1 = x0 + int(canvas_w * 0.20)
        y0 = int(canvas_h * (0.34 + ((b + seed_idx) % 2) * 0.03))
        y1 = int(canvas_h * 0.56)
        draw.rectangle([(x0, y0), (x1, y1)], fill=b_colors[(b + seed_idx) % len(b_colors)])
        draw.rectangle([(x0 + 24, y0 + 36), (x0 + 74, y0 + 86)], fill=(220, 245, 255))

    draw.rectangle([(0, int(canvas_h * 0.56)), (canvas_w, canvas_h)], fill=(75, 168, 86))
    draw.rectangle([(0, int(canvas_h * 0.64)), (canvas_w, int(canvas_h * 0.80))], fill=(58, 62, 74))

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
    tmp_path = f"{out_path}.raw"
    for attempt in range(2):
        try:
            encoded = urllib.parse.quote(prompt)
            url = (
                f"https://image.pollinations.ai/prompt/{encoded}"
                f"?width=768&height=1344&seed={seed + attempt}&nologo=true"
            )
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            if len(data) < 8000:
                raise ValueError("Pollinations returned a tiny response")
            with open(tmp_path, "wb") as f:
                f.write(data)
            _finalize_crisp_image(tmp_path, out_path, width, height, condition_type)
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            return True
        except urllib.error.HTTPError as e:
            print(f"Pollinations image failed (try {attempt + 1}): {e}")
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            if e.code == 402:
                # Free per-IP limit reached (shared GitHub runner IPs hit it often); stop asking this run
                POLL_STATE["disabled"] = True
                return False
            time.sleep(4 * (attempt + 1))
        except Exception as e:
            print(f"Pollinations image failed (try {attempt + 1}): {e}")
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            time.sleep(4 * (attempt + 1))
    return False


def _try_cloudflare_account(
    acct: dict, prompt: str, out_path: str, width: int, height: int, condition_type: BeatCondition
) -> bool:
    url = (
        f"https://api.cloudflare.com/client/v4/accounts/{acct['id']}"
        "/ai/run/@cf/black-forest-labs/flux-1-schnell"
    )
    tmp_path = f"{out_path}.cf.png"
    for attempt in range(2):
        try:
            payload = json.dumps({"prompt": prompt[:2000]}).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=payload,
                headers={
                    "Authorization": f"Bearer {acct['token']}",
                    "Content-Type": "application/json",
                },
            )
            with urllib.request.urlopen(req, timeout=90) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            b64 = (body.get("result") or {}).get("image")
            if not b64:
                raise ValueError(f"no image in response: {str(body)[:200]}")
            with open(tmp_path, "wb") as f:
                f.write(base64.b64decode(b64))
            _finalize_crisp_image(tmp_path, out_path, width, height, condition_type)
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            return True
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="ignore")[:300]
            print(f"{acct['label']} image failed (try {attempt + 1}): HTTP {e.code} {detail}")
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            lowered = detail.lower()
            if e.code in (401, 403) or "4006" in detail or "daily free allocation" in lowered:
                acct["disabled"] = True
                print(f"{acct['label']} is unavailable (bad token or daily free limit); skipping it this run.")
                return False
            time.sleep(3 * (attempt + 1))
        except Exception as e:
            print(f"{acct['label']} image failed (try {attempt + 1}): {e}")
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            time.sleep(3 * (attempt + 1))
    return False


def _generate_via_cloudflare(
    prompt: str, out_path: str, width: int, height: int, condition_type: BeatCondition
) -> bool:
    """Try each Cloudflare account in order; a spent or broken account is skipped for the rest of the run."""
    for acct in CF_ACCOUNTS:
        if acct["disabled"]:
            continue
        if _try_cloudflare_account(acct, prompt, out_path, width, height, condition_type):
            return True
        if acct["disabled"] and any(not a["disabled"] for a in CF_ACCOUNTS):
            print("Switching to the next Cloudflare account...")
    return False


def _reuse_earlier_image(out_path: str, condition_type: BeatCondition, seed_idx: int) -> bool:
    """When every provider fails, reuse a real image from this run (different camera move)."""
    if not GENERATED_IMAGES:
        return False
    same_type = [p for p, c in GENERATED_IMAGES if c == condition_type and os.path.exists(p)]
    pool = same_type or [p for p, _ in GENERATED_IMAGES if os.path.exists(p)]
    if not pool:
        return False
    shutil.copyfile(pool[seed_idx % len(pool)], out_path)
    return True


def _clean_visual_text(text: str) -> str:
    cleaned = re.sub(
        r"\b(?:a|an)\s+(?:cinematic\s+|realistic\s+)*(?:photo|photograph|portrait)\s+of\b",
        "",
        text,
        flags=re.IGNORECASE,
    )
    cleaned = BAD_STYLE_WORDS.sub("", cleaned)
    return re.sub(r"\s{2,}", " ", cleaned).strip(" ,.")


def _subject_text(plan: ShortEpisodePlan, beat: VisualBeat) -> str:
    """Fixed looks of the characters visible in this beat (keeps them consistent between pictures)."""
    cast = {c.name.strip().lower(): c for c in plan.characters}
    chosen = []
    for name in beat.characters_in_shot:
        c = cast.get(name.strip().lower())
        if c and c not in chosen:
            chosen.append(c)
    chosen = chosen[:2]
    if not chosen and beat.condition_type in ("narrator_reaction", "situation_action") and plan.characters:
        chosen = [plan.characters[0]]
    if not chosen and beat.condition_type in ("narrator_reaction", "situation_action"):
        return ROBLOX_AVATAR
    return " and ".join(f"a blocky Roblox character, {_clean_visual_text(c.look)}" for c in chosen)


def generate_beat_image(
    hf_client: InferenceClient,
    beat: VisualBeat,
    plan: ShortEpisodePlan,
    out_path: str,
    width: int,
    height: int,
    seed_idx: int,
) -> str:
    """Create one beat image. Returns the source: cloudflare, hf, pollinations, reused or fallback."""
    situation = _clean_visual_text(beat.scene_condition)
    action = _clean_visual_text(beat.visual_prompt)
    world = _clean_visual_text(plan.world_setting) or "colorful blocky Roblox town with flat gray roads"
    camera = CAMERA_TEXT.get(beat.camera, "medium shot")
    who = _subject_text(plan, beat)

    if beat.condition_type == "clue_closeup":
        focus = f"close-up of the key object: {situation}"
    elif beat.condition_type == "town_setting":
        focus = f"{situation}, wide view of the location"
    elif beat.condition_type == "narrator_reaction":
        focus = f"{situation}, expressive blocky face"
    else:
        focus = situation

    parts = [STYLE_PREFIX, camera, who, focus, action, f"Setting: {world}", "Main subject centered in the frame"]
    full_prompt = ". ".join(p for p in parts if p) + "."

    image_models = [
        "black-forest-labs/FLUX.1-schnell",
        "stabilityai/sdxl-turbo",
    ]

    if _generate_via_cloudflare(full_prompt, out_path, width, height, beat.condition_type):
        IMAGE_STATS["cloudflare"] += 1
        GENERATED_IMAGES.append((out_path, beat.condition_type))
        return "cloudflare"

    if not HF_STATE["disabled"]:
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
                    IMAGE_STATS["hf"] += 1
                    GENERATED_IMAGES.append((out_path, beat.condition_type))
                    return "hf"
                except Exception as e:
                    if os.path.exists(tmp_hf):
                        os.remove(tmp_hf)
                    msg = str(e)
                    print(f"HF attempt failed ({model_name}, try {attempt + 1}): {msg[:160]}")
                    if "402" in msg or "Payment Required" in msg or "depleted" in msg.lower():
                        HF_STATE["disabled"] = True
                        print("HF credits look used up; skipping HF for the rest of this run.")
                        break
                    time.sleep(2 * (attempt + 1))
            if HF_STATE["disabled"]:
                break

    if not POLL_STATE["disabled"] and _generate_via_pollinations(
        full_prompt, out_path, width, height, seed=3000 + seed_idx * 43, condition_type=beat.condition_type
    ):
        IMAGE_STATS["pollinations"] += 1
        GENERATED_IMAGES.append((out_path, beat.condition_type))
        return "pollinations"

    if _reuse_earlier_image(out_path, beat.condition_type, seed_idx):
        print(f"All providers failed for {out_path}; reusing an earlier image from this run.")
        IMAGE_STATS["reused"] += 1
        return "reused"

    print(f"WARNING: Image providers failed for {out_path}; drawing Roblox scene fallback.")
    _draw_roblox_fallback_scene(out_path, width, height, seed_idx)
    IMAGE_STATS["fallback"] += 1
    return "fallback"


def _get_beat_motion_expr(condition_type: BeatCondition, beat_idx: int, frames: int) -> str:
    # Zoom never goes above 1.16 so the picture does not turn pixelated
    f_denom = max(frames - 1, 1)
    if condition_type == "clue_closeup":
        return f"zoom='1.04+0.12*(on/{f_denom})':x='iw/2-(iw/zoom/2)':y='ih*0.44-(ih/zoom*0.44)'"
    if condition_type == "narrator_reaction":
        if beat_idx % 2 == 0:
            return f"zoom='1.03+0.10*(on/{f_denom})':x='iw/2-(iw/zoom/2)':y='ih*0.38-(ih/zoom*0.38)'"
        return f"zoom='1.12':x='(iw-iw/zoom)*(0.2+0.6*(on/{f_denom}))':y='ih*0.38-(ih/zoom*0.38)'"
    if condition_type == "town_setting":
        if beat_idx % 2 == 0:
            return f"zoom='1.12':x='(iw-iw/zoom)*(on/{f_denom})':y='(ih-ih/zoom)*0.5'"
        return f"zoom='1.12':x='(iw-iw/zoom)*(1-on/{f_denom})':y='(ih-ih/zoom)*0.5'"
    # situation_action: slow pull-back
    return f"zoom='1.16-0.12*(on/{f_denom})':x='iw/2-(iw/zoom/2)':y='ih*0.42-(ih/zoom*0.42)'"


def _trim_audio_segment(src_audio: str, dst_m4a: str, start_sec: float, dur_sec: float):
    # .m4a with faststart so ffprobe can read the duration reliably
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-ss", f"{start_sec:.3f}", "-t", f"{dur_sec:.3f}", "-i", src_audio,
        "-vn", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", dst_m4a,
    ]
    subprocess.run(cmd, check=True)


def _slice_srt_for_window(src_srt: str, dst_srt: str, w_start: float, w_end: float):
    """Keep the caption cues whose middle falls inside the window, shifted so the window begins at 0."""
    try:
        with open(src_srt, "r", encoding="utf-8") as f:
            raw = f.read()
    except OSError:
        raw = ""

    blocks = []
    idx = 1
    for block in re.split(r"\n\s*\n", raw.strip()):
        lines = block.strip().splitlines()
        if len(lines) < 3 or "-->" not in lines[1]:
            continue
        start_txt, end_txt = [p.strip() for p in lines[1].split("-->", 1)]
        start = _parse_srt_ts(start_txt)
        end = _parse_srt_ts(end_txt)
        if not (w_start <= (start + end) / 2.0 < w_end):
            continue
        new_start = max(start - w_start, 0.0)
        new_end = max(min(end, w_end) - w_start, new_start + 0.12)
        text = " ".join(line.strip() for line in lines[2:])
        blocks.append(f"{idx}\n{_format_srt_ts(new_start)} --> {_format_srt_ts(new_end)}\n{text}\n")
        idx += 1

    with open(dst_srt, "w", encoding="utf-8") as f:
        f.write("\n".join(blocks))


def _ass_ts(seconds: float) -> str:
    cs = max(int(round(seconds * 100)), 0)
    h, rem = divmod(cs, 360000)
    m, rem = divmod(rem, 6000)
    s, c = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{c:02d}"


def _srt_to_ass(srt_path: str, ass_path: str, width: int, height: int) -> bool:
    """Write an ASS caption file whose sizes are real pixels (PlayRes equals the video size)."""
    try:
        with open(srt_path, "r", encoding="utf-8") as f:
            raw = f.read()
    except OSError:
        return False

    events = []
    for block in re.split(r"\n\s*\n", raw.strip()):
        lines = block.strip().splitlines()
        if len(lines) < 3 or "-->" not in lines[1]:
            continue
        start_txt, end_txt = [p.strip() for p in lines[1].split("-->", 1)]
        text = " ".join(line.strip() for line in lines[2:]).replace("{", "(").replace("}", ")")
        events.append(
            f"Dialogue: 0,{_ass_ts(_parse_srt_ts(start_txt))},{_ass_ts(_parse_srt_ts(end_txt))},"
            f"Default,,0,0,0,,{text}"
        )
    if not events:
        return False

    outline = max(CAPTION_FONT_SIZE // 10, 3)
    header = (
        "[Script Info]\nScriptType: v4.00+\n"
        f"PlayResX: {width}\nPlayResY: {height}\nWrapStyle: 2\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
        "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,DejaVu Sans,{CAPTION_FONT_SIZE},&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,"
        f"-1,0,0,0,100,100,0,0,1,{outline},2,2,40,40,{CAPTION_MARGIN_V},1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    with open(ass_path, "w", encoding="utf-8") as f:
        f.write(header + "\n".join(events) + "\n")
    return True


def build_beat_clip(
    img_path: str,
    seg_audio_path: str,
    seg_srt_path: str,
    clip_path: str,
    width: int,
    height: int,
    condition_type: BeatCondition,
    beat_idx: int,
):
    dur = get_audio_duration(seg_audio_path)
    frames = max(int(round(dur * FPS)), FPS)
    zoom_expr = _get_beat_motion_expr(condition_type, beat_idx, frames)

    ass_path = os.path.splitext(seg_srt_path)[0] + ".ass"
    has_subs = _srt_to_ass(seg_srt_path, ass_path, width, height)
    vf_base = (
        f"scale={width*2}:{height*2},zoompan={zoom_expr}:d={frames}:s={width}x{height}:fps={FPS},"
        "format=yuv420p"
    )
    vf_with_subs = f"{vf_base},ass=filename='{ass_path}'" if has_subs else vf_base

    def _cmd(vf: str) -> list[str]:
        return [
            "ffmpeg", "-y", "-loglevel", "error", "-loop", "1", "-i", img_path, "-i", seg_audio_path,
            "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-t", f"{dur:.3f}", clip_path,
        ]

    try:
        subprocess.run(_cmd(vf_with_subs), check=True)
    except subprocess.CalledProcessError:
        print(f"Caption render failed for {clip_path}; building without captions.")
        subprocess.run(_cmd(vf_base), check=True)


def concat_clips(clip_paths: list[str], output_mp4: str, max_seconds: float = MAX_TOTAL_SEC):
    list_file = f"{output_mp4}.txt"
    with open(list_file, "w", encoding="utf-8") as f:
        for p in clip_paths:
            f.write(f"file '{os.path.abspath(p)}'\n")
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", list_file,
        "-t", str(max_seconds),
        "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-movflags", "+faststart", output_mp4,
    ]
    subprocess.run(cmd, check=True)


def upload_video(youtube, video_path: str, title: str, description: str, tags: list[str]):
    clean_tags = [t.strip() for t in tags if t and t.strip()][:15]
    body = {
        "snippet": {
            "title": safe_title(title),
            "description": description,
            "tags": clean_tags,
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


def _rate_pct(rate: str) -> int:
    m = re.match(r"\s*([+-]?\d+)\s*%", rate)
    return int(m.group(1)) if m else 0


def _rate_for_target(total_sec: float, current_pct: int) -> int:
    """Speech-rate percent that should bring the narration close to TARGET_SEC."""
    factor = (1 + current_pct / 100.0) * total_sec / TARGET_SEC
    return max(MIN_RATE_PCT, min(MAX_RATE_PCT, round((factor - 1) * 100)))


async def synthesize_all_audio(scenes: list[Scene], rate: str = SPEECH_RATE) -> list[dict]:
    """Make the voice for every scene first, so we know the real runtime before spending image credits."""
    os.makedirs("work", exist_ok=True)
    items = []
    for i, scene in enumerate(scenes):
        mp3 = f"work/scene_{i}_full.mp3"
        srt = f"work/scene_{i}_full.srt"
        await generate_tts(scene.narration, mp3, srt, rate)
        items.append({"mp3": mp3, "srt": srt, "dur": get_audio_duration(mp3)})
        await asyncio.sleep(0.3)
    return items


async def build_daily_short(
    plan: ShortEpisodePlan, audio_items: list[dict], hf_client: InferenceClient, out_mp4: str
):
    width, height = 720, 1280
    clips = []
    beat_counter = 0

    for i, (scene, audio) in enumerate(zip(plan.scenes, audio_items)):
        full_mp3, full_srt, total_dur = audio["mp3"], audio["srt"], audio["dur"]

        beats = list(scene.beats[:BEATS_PER_SCENE]) if scene.beats else []
        while len(beats) < BEATS_PER_SCENE:
            beats.append(
                VisualBeat(
                    condition_type="narrator_reaction",
                    camera="medium",
                    characters_in_shot=[],
                    scene_condition=scene.narration,
                    visual_prompt=f"the narrator reacts while: {scene.narration}",
                )
            )

        step = total_dur / BEATS_PER_SCENE
        windows = [
            (k * step, (k + 1) * step if k < BEATS_PER_SCENE - 1 else total_dur)
            for k in range(BEATS_PER_SCENE)
        ]

        for b_idx, (beat, (w_start, w_end)) in enumerate(zip(beats, windows)):
            seg_dur = max(w_end - w_start, 0.6)
            seg_m4a = f"work/beat_{i}_{b_idx}.m4a"
            seg_srt = f"work/beat_{i}_{b_idx}.srt"
            png = f"work/beat_{i}_{b_idx}.png"
            mp4 = f"work/beat_{i}_{b_idx}.mp4"

            _trim_audio_segment(full_mp3, seg_m4a, w_start, seg_dur)
            _slice_srt_for_window(full_srt, seg_srt, w_start, w_end)
            generate_beat_image(hf_client, beat, plan, png, width, height, seed_idx=beat_counter)
            if IMAGE_STATS["fallback"] > MAX_FALLBACK_IMAGES or IMAGE_STATS["reused"] > MAX_REUSED_IMAGES:
                raise RuntimeError(
                    "Too many images could not be generated (plain drawings: "
                    f"{IMAGE_STATS['fallback']}/{MAX_FALLBACK_IMAGES}, reused: "
                    f"{IMAGE_STATS['reused']}/{MAX_REUSED_IMAGES}); stopping before upload. Stats: {IMAGE_STATS}"
                )
            build_beat_clip(png, seg_m4a, seg_srt, mp4, width, height, beat.condition_type, beat_counter)
            clips.append(mp4)
            beat_counter += 1

        await asyncio.sleep(0.5)

    concat_clips(clips, out_mp4, max_seconds=MAX_TOTAL_SEC)


async def main():
    print(f"Cloudflare accounts configured: {len(CF_ACCOUNTS)}")
    history = load_history()
    youtube = get_youtube_service()
    hf_client = InferenceClient(token=HF_TOKEN)

    trending = fetch_trending_roblox_topics(youtube)

    plan = None
    audio_items: list[dict] = []
    notes = ""
    for plan_try in range(3):
        candidate = generate_short_script(trending, history, notes)
        words = sum(_word_count(sc.narration) for sc in candidate.scenes)
        print(f"Generated script: {candidate.short_title} ({words} words)")

        rate_pct = _rate_pct(SPEECH_RATE)
        items = await synthesize_all_audio(candidate.scenes, f"{rate_pct:+d}%")
        total = sum(item["dur"] for item in items)
        print(f"Narration length: {total:.1f}s at {rate_pct:+d}% speed")

        if not (MIN_TOTAL_SEC <= total <= MAX_TOTAL_SEC):
            # Same script, different speech speed: cheaper and more reliable than a new script
            new_pct = _rate_for_target(total, rate_pct)
            if new_pct != rate_pct:
                print(f"Adjusting speech speed to {new_pct:+d}% to fit the target length...")
                items = await synthesize_all_audio(candidate.scenes, f"{new_pct:+d}%")
                total = sum(item["dur"] for item in items)
                print(f"Narration length: {total:.1f}s at {new_pct:+d}% speed")

        if MIN_TOTAL_SEC <= total <= MAX_TOTAL_SEC:
            plan, audio_items = candidate, items
            break
        if total > MAX_TOTAL_SEC:
            notes = (
                f"The last script was {total:.0f} seconds when spoken, which is too long. "
                "Make every scene 14-15 words."
            )
        else:
            notes = (
                f"The last script was only {total:.0f} seconds when spoken, which is too short. "
                "Make every scene 17-18 words."
            )

    if plan is None:
        raise RuntimeError("Could not get narration between 120 and 162 seconds; nothing was uploaded.")

    await build_daily_short(plan, audio_items, hf_client, "short_today.mp4")
    print("Image sources used:", IMAGE_STATS)

    final_len = get_audio_duration("short_today.mp4")
    if not (MIN_TOTAL_SEC - 1 <= final_len <= MAX_TOTAL_SEC + 1):
        raise RuntimeError(f"Final video is {final_len:.1f}s, outside 120-162s; nothing was uploaded.")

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
    print("Updated history.json; the workflow step commits it.")


if __name__ == "__main__":
    asyncio.run(main())
