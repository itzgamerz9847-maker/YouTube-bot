import asyncio
import json
import os
import re
import subprocess
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

import edge_tts
from google import genai
from google.genai import types
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
from huggingface_hub import InferenceClient
from PIL import Image, ImageDraw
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
    narration: str = Field(description="Fast-paced spoken storytelling line (12-16 words).")
    visual_prompt: str = Field(
        description=(
            "Detailed 3D Roblox town scene with blocky Roblox characters, houses, street, cars or trees, "
            "expressive faces, cinematic lighting, no text."
        )
    )


class ShortEpisodePlan(BaseModel):
    short_title: str = Field(description="Viral YouTube Shorts title starting strictly with 'In my town' and ending with #Shorts")
    description: str = Field(description="SEO YouTube Shorts description for the story.")
    tags: list[str] = Field(description="12 relevant Roblox animation tags.")
    scenes: list[Scene] = Field(
        description="28 distinct fast-paced scenes telling a complete 2.0 to 2.6 minute Roblox story starting with 'In my town,'."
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
        return [
            "In my town everyone has a secret Roblox power",
            "In my town nobody goes outside after midnight",
        ]


def generate_short_script(trending_titles: list[str], past_titles: list[str]) -> ShortEpisodePlan:
    client = genai.Client(api_key=GEMINI_API_KEY)
    prompt = f"""
    You are a viral Roblox animation YouTube Shorts storyteller.
    Trending Roblox video titles right now: {json.dumps(trending_titles)}
    Previously used titles on our channel (DO NOT REPEAT THESE PLOTS): {json.dumps(past_titles[-30:])}

    Create a brand-new, high-retention 2.0 to 2.6 minute Roblox animation Short.
    STRICT RULES:
    1. `short_title` MUST start with the exact words: "In my town" and include #Shorts at the end.
    2. Scene 1's `narration` MUST start with: "In my town,"
    3. Write exactly 28 scenes in `scenes`. Each scene's `narration` MUST be 13-17 words (around 380-430 words total across all 28 scenes) so that at fast speech speed the total runtime lands between 125 and 158 seconds (2.1 to 2.6 minutes).
    4. Keep the pacing intense: hook in scene 1, fast escalation, mystery clues, shocking twist around scene 22, and a punchy ending.
    5. Every `visual_prompt` MUST include blocky Roblox characters in action AND a full town environment (colorful houses, town road, school/park/shops, sky, lighting) — never just a close-up wall or empty background, and never any text in the image.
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
                        response_schema=ShortEpisodePlan,
                        temperature=0.88,
                    ),
                )
                return ShortEpisodePlan.model_validate_json(response.text)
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
        dur = get_audio_duration(mp3_path)
        srt_text = _build_3word_srt_fallback(text, dur).strip()

    with open(srt_path, "w", encoding="utf-8") as f:
        f.write(srt_text + "\n")


def _generate_via_pollinations(prompt: str, out_path: str, width: int, height: int, seed: int) -> bool:
    try:
        encoded = urllib.parse.quote(prompt)
        url = f"https://image.pollinations.ai/prompt/{encoded}?width={width}&height={height}&seed={seed}&nologo=true"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        tmp_path = f"{out_path}.raw"
        with urllib.request.urlopen(req, timeout=35) as resp:
            data = resp.read()
        if len(data) < 4000:
            return False
        with open(tmp_path, "wb") as f:
            f.write(data)
        with Image.open(tmp_path) as im:
            im.convert("RGB").resize((width, height), Image.LANCZOS).save(out_path)
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        return True
    except Exception as e:
        print(f"Pollinations image failed: {e}")
        return False


def generate_roblox_image(hf_client: InferenceClient, prompt: str, out_path: str, width: int, height: int, idx: int = 0):
    full_prompt = (
        f"3D Roblox animation render, {prompt}, blocky Roblox characters with faces and outfits, "
        "full Roblox town street with colorful houses, trees, and sky, bright cinematic lighting, no text, no watermark"
    )
    image_models = [
        "black-forest-labs/FLUX.1-schnell",
        "stabilityai/sdxl-turbo",
    ]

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
                print(f"HF attempt failed ({model_name}, try {attempt + 1}): {e}")
                time.sleep(2 * (attempt + 1))

    if _generate_via_pollinations(full_prompt, out_path, width, height, seed=1000 + idx * 37):
        print(f"Generated {out_path} via Pollinations.")
        return

    print(f"WARNING: All image providers failed for {out_path}; using dark town backdrop.")
    img = Image.new("RGB", (width, height), color=(24, 34, 62))
    draw = ImageDraw.Draw(img)
    draw.rectangle([(0, int(height * 0.72)), (width, height)], fill=(38, 42, 52))
    img.save(out_path)


def _get_dynamic_motion_expr(idx: int, frames: int) -> str:
    mode = idx % 5
    if mode == 0:
        return "zoom='min(zoom+0.0020,1.22)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
    elif mode == 1:
        return f"zoom='1.16':x='(iw-iw/zoom)*(on/{frames})':y='(ih-ih/zoom)/2'"
    elif mode == 2:
        return "zoom='if(lte(zoom,1.02),1.22,max(1.02,zoom-0.0020))':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
    elif mode == 3:
        return f"zoom='1.16':x='(iw-iw/zoom)*(1-on/{frames})':y='(ih-ih/zoom)/2'"
    else:
        return f"zoom='min(zoom+0.0016,1.20)':x='(iw-iw/zoom)*(0.25+0.5*on/{frames})':y='(ih-ih/zoom)*(0.85-0.35*on/{frames})'"


def build_scene_clip(img_path: str, mp3_path: str, srt_path: str, clip_path: str, width: int, height: int, idx: int):
    dur = get_audio_duration(mp3_path)
    frames = max(int(dur * 25), 25)
    zoom_expr = _get_dynamic_motion_expr(idx, frames)

    # Compact 3-word caption near bottom of vertical 720x1280 frame
    style = (
        "FontName=DejaVu Sans,FontSize=12,Bold=1,"
        "PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BackColour=&H99000000,"
        "BorderStyle=1,Outline=2,Shadow=1,Alignment=2,MarginV=140"
    )
    vf_with_subs = (
        f"scale={width*2}:{height*2},"
        f"zoompan={zoom_expr}:d={frames}:s={width}x{height}:fps=25,"
        f"subtitles=filename='{srt_path}':force_style='{style}'"
    )
    cmd = [
        "ffmpeg", "-y", "-loop", "1", "-i", img_path, "-i", mp3_path,
        "-vf", vf_with_subs, "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k", "-shortest", clip_path,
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
            "-c:a", "aac", "-b:a", "128k", "-shortest", clip_path,
        ]
        subprocess.run(fallback_cmd, check=True)


def concat_clips(clip_paths: list[str], output_mp4: str, max_seconds: float = 162.0):
    list_file = f"{output_mp4}.txt"
    with open(list_file, "w") as f:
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
    for i, scene in enumerate(scenes):
        mp3 = f"work/short_{i}.mp3"
        srt = f"work/short_{i}.srt"
        png = f"work/short_{i}.png"
        mp4 = f"work/short_{i}.mp4"
        await generate_tts(scene.narration, mp3, srt)
        generate_roblox_image(hf_client, scene.visual_prompt, png, width, height, idx=i)
        build_scene_clip(png, mp3, srt, mp4, width, height, i)
        clips.append(mp4)
    concat_clips(clips, out_mp4, max_seconds=162.0)


async def main():
    history = json.load(open(HISTORY_FILE)) if os.path.exists(HISTORY_FILE) else []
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

    history.append(plan.short_title)
    with open(HISTORY_FILE, "w") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    asyncio.run(main())
        
