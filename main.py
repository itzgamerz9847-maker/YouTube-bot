import asyncio
import json
import os
import re
import subprocess
import textwrap
import time
from datetime import datetime, timedelta, timezone

import edge_tts
from google import genai
from google.genai import types
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
from huggingface_hub import InferenceClient
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, Field

GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
HF_TOKEN = os.environ["HF_TOKEN"]
CLIENT_ID = os.environ["CLIENT_ID"]
CLIENT_SECRET = os.environ["CLIENT_SECRET"]
REFRESH_TOKEN = os.environ["REFRESH_TOKEN"]

VOICE = "en-US-AndrewNeural"
SPEECH_RATE = "+24%"
SPEECH_PITCH = "+0Hz"
HISTORY_FILE = "history.json"


class Scene(BaseModel):
    narration: str = Field(description="Spoken storytelling line for this scene.")
    visual_prompt: str = Field(
        description="3D Roblox game render prompt: blocky Roblox avatars, Brookhaven town setting, dramatic lighting."
    )


class EpisodePlan(BaseModel):
    long_title: str = Field(description="YouTube title starting strictly with 'In my town'")
    short_title: str = Field(description="Shorts title starting strictly with 'In my town' and ending with #Shorts")
    description: str = Field(description="SEO YouTube description for the episode.")
    tags: list[str] = Field(description="10 relevant Roblox animation tags.")
    long_scenes: list[Scene] = Field(
        description="36 distinct scenes telling a complete 7-to-8 minute Roblox story starting with 'In my town...'."
    )
    short_scenes: list[Scene] = Field(
        description="8 fast-paced scenes telling a 45-to-55 second cliffhanger version starting with 'In my town...'."
    )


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
        return ["In my town everyone has a secret Roblox power", "In my town nobody goes outside after midnight"]


def generate_scripts(trending_titles: list[str], past_titles: list[str]) -> EpisodePlan:
    client = genai.Client(api_key=GEMINI_API_KEY)
    prompt = f"""
    You are a viral Roblox animation YouTube storyteller.
    Trending Roblox video titles right now: {json.dumps(trending_titles)}
    Previously used titles on our channel (DO NOT REPEAT THESE PLOTS): {json.dumps(past_titles[-30:])}

    Create a brand-new, high-retention Roblox animation story.
    STRICT RULES:
    1. Both `long_title` and `short_title` MUST start with the exact words: "In my town"
    2. The very first scene's `narration` in both `long_scenes` and `short_scenes` MUST start with: "In my town,"
    3. Write 36 detailed scenes for `long_scenes` (each narration 25-35 words so total runtime reaches ~7-8 minutes) with a strong beginning, rising mystery, plot twist, and resolution.
    4. Write 8 punchy scenes for `short_scenes` (each narration 12-16 words so total runtime is 45-55 seconds).
    5. Every `visual_prompt` must describe a high-quality 3D Roblox animation frame (blocky Roblox characters, expressive faces, Brookhaven-style town streets/houses/schools, cinematic lighting, no text in image).
    """

    models_to_try = ["gemini-3.5-flash-lite", "gemini-2.5-flash-lite"]
    last_err = None

    for model_name in models_to_try:
        for attempt in range(3):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=EpisodePlan,
                        temperature=0.85,
                    ),
                )
                return EpisodePlan.model_validate_json(response.text)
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


def _build_short_cues_from_words(word_events: list[tuple[float, float, str]], chunk_size: int = 3) -> str:
    if not word_events:
        return ""
    blocks = []
    idx = 1
    for i in range(0, len(word_events), chunk_size):
        chunk = word_events[i : i + chunk_size]
        start_s = chunk[0][0]
        end_s = max(chunk[-1][1], start_s + 0.25)
        if i + chunk_size < len(word_events):
            next_start = word_events[i + chunk_size][0]
            if next_start > end_s:
                end_s = min(next_start, end_s + 0.12)
        words = " ".join(w.strip() for _, _, w in chunk if w.strip()).upper()
        if not words:
            continue
        blocks.append(f"{idx}\n{_format_srt_ts(start_s)} --> {_format_srt_ts(end_s)}\n{words}\n")
        idx += 1
    return "\n".join(blocks)


async def generate_tts(text: str, mp3_path: str, srt_path: str):
    communicate = edge_tts.Communicate(
        text,
        VOICE,
        rate=SPEECH_RATE,
        pitch=SPEECH_PITCH,
    )
    submaker = edge_tts.SubMaker()
    word_events: list[tuple[float, float, str]] = []

    with open(mp3_path, "wb") as f:
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                f.write(chunk["data"])
            elif chunk["type"] in ("WordBoundary", "SentenceBoundary"):
                submaker.feed(chunk)
                if chunk["type"] == "WordBoundary":
                    start_s = chunk.get("offset", 0) / 10_000_000.0
                    dur_s = chunk.get("duration", 2_000_000) / 10_000_000.0
                    word_text = chunk.get("text", "")
                    if word_text:
                        word_events.append((start_s, start_s + dur_s, word_text))

    srt_text = _build_short_cues_from_words(word_events, chunk_size=3).strip()
    if not srt_text:
        srt_text = submaker.get_srt().strip()
    if not srt_text:
        clean_line = re.sub(r"\s+", " ", text).strip().upper()
        srt_text = f"1\n00:00:00,000 --> 00:00:06,000\n{clean_line}\n"

    with open(srt_path, "w", encoding="utf-8") as f:
        f.write(srt_text + "\n")


def generate_roblox_image(hf_client: InferenceClient, prompt: str, out_path: str, width: int, height: int):
    full_prompt = (
        f"3D Roblox animation movie still, {prompt}, blocky Roblox avatar characters, "
        "vibrant colors, Blender Cycles render, Roblox Brookhaven aesthetic, high detail, 4k, no text"
    )
    image_models = [
        "black-forest-labs/FLUX.1-schnell",
        "stabilityai/sdxl-turbo",
    ]
    last_err = None

    for model_name in image_models:
        for attempt in range(2):
            try:
                img = hf_client.text_to_image(
                    full_prompt,
                    model=model_name,
                    width=width,
                    height=height,
                )
                img.save(out_path)
                return
            except Exception as e:
                last_err = e
                print(f"Image attempt failed ({model_name}, try {attempt + 1}): {e}")
                time.sleep(2 * (attempt + 1))

    print(f"All image models failed for {out_path}: {last_err}")
    img = Image.new("RGB", (width, height), color=(22, 32, 64))
    draw = ImageDraw.Draw(img)
    draw.rectangle([(0, int(height * 0.65)), (width, height)], fill=(35, 75, 55))
    draw.rectangle([(int(width * 0.42), int(height * 0.35)), (int(width * 0.58), int(height * 0.72))], fill=(245, 200, 60))
    img.save(out_path)


def get_audio_duration(mp3_path: str) -> float:
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", mp3_path
    ]
    out = subprocess.check_output(cmd).decode().strip()
    return max(float(out), 1.5)


def build_scene_clip(img_path: str, mp3_path: str, srt_path: str, clip_path: str, width: int, height: int, idx: int):
    dur = get_audio_duration(mp3_path)
    frames = max(int(dur * 25), 25)
    if idx % 2 == 0:
        zoom_expr = "zoom='min(zoom+0.0015,1.20)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
    else:
        zoom_expr = "zoom='if(lte(zoom,1.0),1.20,max(1.001,zoom-0.0015))':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"

    is_vertical = height > width
    font_size = 18 if is_vertical else 17
    margin_v = 110 if is_vertical else 48
    style = (
        f"FontName=DejaVu Sans,FontSize={font_size},Bold=1,"
        f"PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BackColour=&H80000000,"
        f"BorderStyle=1,Outline=3,Shadow=1,Alignment=2,MarginV={margin_v}"
    )
    vf_with_subs = (
        f"scale={width*2}:{height*2},"
        f"zoompan={zoom_expr}:d={frames}:s={width}x{height}:fps=25,"
        f"subtitles=filename='{srt_path}':force_style='{style}'"
    )
    cmd = [
        "ffmpeg", "-y", "-loop", "1", "-i", img_path, "-i", mp3_path,
        "-vf", vf_with_subs, "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k", "-shortest", clip_path
    ]
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError:
        vf_no_subs = (
            f"scale={width*2}:{height*2},"
            f"zoompan={zoom_expr}:d={frames}:s={width}x{height}:fps=25"
        )
        fallback_cmd = [
            "ffmpeg", "-y", "-loop", "1", "-i", img_path, "-i", mp3_path,
            "-vf", vf_no_subs, "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-shortest", clip_path
        ]
        subprocess.run(fallback_cmd, check=True)


def concat_clips(clip_paths: list[str], output_mp4: str, max_seconds: float | None = None):
    list_file = f"{output_mp4}.txt"
    with open(list_file, "w") as f:
        for p in clip_paths:
            f.write(f"file '{os.path.abspath(p)}'\n")
    cmd = ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", list_file]
    if max_seconds:
        cmd.extend(["-t", str(max_seconds)])
    cmd.extend(["-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-c:a", "aac", output_mp4])
    subprocess.run(cmd, check=True)


def create_thumbnail(first_img_path: str, title: str, thumb_path: str):
    img = Image.open(first_img_path).resize((1280, 720))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 64)
    except Exception:
        font = ImageFont.load_default()

    wrapped = textwrap.fill(title.upper()[:45], width=20)
    draw.rectangle([(30, 480), (1250, 690)], fill=(0, 0, 0))
    draw.text((55, 500), wrapped, font=font, fill=(255, 230, 0))
    img.save(thumb_path, "JPEG", quality=92)


def upload_video(youtube, video_path: str, title: str, description: str, tags: list[str], thumb_path: str | None = None):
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
    print(f"Uploaded: {title} -> https://youtu.be/{video_id}")

    if thumb_path and os.path.exists(thumb_path):
        youtube.thumbnails().set(videoId=video_id, media_body=MediaFileUpload(thumb_path)).execute()
    return video_id


async def process_format(scenes: list[Scene], prefix: str, width: int, height: int, hf_client: InferenceClient, out_mp4: str, max_sec: float | None = None):
    os.makedirs("work", exist_ok=True)
    clips = []
    for i, scene in enumerate(scenes):
        mp3 = f"work/{prefix}_{i}.mp3"
        srt = f"work/{prefix}_{i}.srt"
        png = f"work/{prefix}_{i}.png"
        mp4 = f"work/{prefix}_{i}.mp4"
        await generate_tts(scene.narration, mp3, srt)
        generate_roblox_image(hf_client, scene.visual_prompt, png, width, height)
        build_scene_clip(png, mp3, srt, mp4, width, height, i)
        clips.append(mp4)
    concat_clips(clips, out_mp4, max_seconds=max_sec)


async def main():
    history = json.load(open(HISTORY_FILE)) if os.path.exists(HISTORY_FILE) else []
    youtube = get_youtube_service()
    hf_client = InferenceClient(token=HF_TOKEN)

    trending = fetch_trending_roblox_topics(youtube)
    plan = generate_scripts(trending, history)
    print("Generated Episode:", plan.long_title)

    await process_format(plan.long_scenes, "long", 1280, 720, hf_client, "long_today.mp4")
    create_thumbnail("work/long_0.png", plan.long_title, "thumb.jpg")

    await process_format(plan.short_scenes, "short", 720, 1280, hf_client, "short_today.mp4", max_sec=58.0)

    long_id = upload_video(
        youtube,
        "long_today.mp4",
        plan.long_title,
        plan.description,
        plan.tags,
        thumb_path="thumb.jpg",
    )
    short_desc = f"Watch the full story here: https://youtu.be/{long_id}\n\n{plan.description}\n#Shorts #Roblox"
    upload_video(
        youtube,
        "short_today.mp4",
        plan.short_title,
        short_desc,
        plan.tags + ["Shorts"],
    )

    history.append(plan.long_title)
    with open(HISTORY_FILE, "w") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    asyncio.run(main())
        
