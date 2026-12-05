import asyncio
import json
import os
import re
import subprocess
import time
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
        description="3D Roblox animation frame: blocky Roblox avatars, expressive faces, dramatic lighting, Brookhaven town."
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
    5. Every `visual_prompt` must describe a vivid 3D Roblox animation frame (blocky Roblox avatars, dynamic camera angle, expressive faces, Brookhaven-style streets/houses/schools, cinematic lighting, vibrant colors, no text in image).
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
                end_s = min(next_start, end_s + 0.10)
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
        srt_text = f"1\n00:00:00,000 --> 00:00:05,000\n{clean_line}\n"

    with open(srt_path, "w", encoding="utf-8") as f:
        f.write(srt_text + "\n")


def _generate_via_ai_horde(prompt: str, out_path: str, width: int, height: int) -> bool:
    try:
        payload = json.dumps({
            "prompt": prompt,
            "params": {
                "width": 576,
                "height": 1024,
                "steps": 20,
                "n": 1,
            },
            "nsfw": False,
            "r2": True,
        }).encode("utf-8")
        req = urllib.request.Request(
            "https://aihorde.net/api/v2/generate/async",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "apikey": "0000000000",
                "Client-Agent": "YouTubeBot:1.0:github",
            },
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            job = json.loads(resp.read().decode("utf-8"))
        job_id = job.get("id")
        if not job_id:
            return False

        for _ in range(25):
            time.sleep(3)
            check_req = urllib.request.Request(
                f"https://aihorde.net/api/v2/generate/status/{job_id}",
                headers={"Client-Agent": "YouTubeBot:1.0:github"},
            )
            with urllib.request.urlopen(check_req, timeout=15) as status_resp:
                status = json.loads(status_resp.read().decode("utf-8"))
            if status.get("done"):
                gens = status.get("generations", [])
                if gens and gens[0].get("img"):
                    img_url = gens[0]["img"]
                    tmp_path = f"{out_path}.webp"
                    urllib.request.urlretrieve(img_url, tmp_path)
                    with Image.open(tmp_path) as im:
                        im.convert("RGB").resize((width, height), Image.LANCZOS).save(out_path)
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)
                    return True
                return False
    except Exception as e:
        print(f"AI Horde fallback failed: {e}")
    return False


def generate_roblox_image(hf_client: InferenceClient, prompt: str, out_path: str, width: int, height: int):
    full_prompt = (
        f"3D Roblox animation movie frame, {prompt}, blocky Roblox avatar characters, "
        "vibrant colors, Blender Cycles 3D render, Roblox Brookhaven aesthetic, cinematic lighting, high detail, no text"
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

    if _generate_via_ai_horde(full_prompt, out_path, width, height):
        print(f"Generated {out_path} via AI Horde fallback.")
        return

    print(f"All image providers failed for {out_path}; drawing styled scene card.")
    img = Image.new("RGB", (width, height), color=(18, 28, 58))
    draw = ImageDraw.Draw(img)
    draw.rectangle([(0, int(height * 0.62)), (width, height)], fill=(32, 78, 54))
    draw.rectangle([(int(width * 0.40), int(height * 0.34)), (int(width * 0.60), int(height * 0.70))], fill=(245, 198, 55))
    img.save(out_path)


def get_audio_duration(mp3_path: str) -> float:
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", mp3_path
    ]
    out = subprocess.check_output(cmd).decode().strip()
    return max(float(out), 1.5)


def _get_dynamic_motion_expr(idx: int, frames: int) -> str:
    mode = idx % 5
    if mode == 0:
        # Fast dramatic zoom-in toward center
        return "zoom='min(zoom+0.0022,1.26)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
    elif mode == 1:
        # Pan left-to-right with slight zoom
        return f"zoom='1.18':x='(iw-iw/zoom)*(on/{frames})':y='(ih-ih/zoom)/2'"
    elif mode == 2:
        # Zoom-out reveal
        return "zoom='if(lte(zoom,1.02),1.26,max(1.02,zoom-0.0022))':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
    elif mode == 3:
        # Pan right-to-left with slight zoom
        return f"zoom='1.18':x='(iw-iw/zoom)*(1-on/{frames})':y='(ih-ih/zoom)/2'"
    else:
        # Diagonal upward camera tilt + zoom
        return f"zoom='min(zoom+0.0018,1.24)':x='(iw-iw/zoom)*(0.3+0.4*on/{frames})':y='(ih-ih/zoom)*(1-on/{frames})'"


def build_scene_clip(img_path: str, mp3_path: str, srt_path: str, clip_path: str, width: int, height: int, idx: int):
    dur = get_audio_duration(mp3_path)
    frames = max(int(dur * 25), 25)
    zoom_expr = _get_dynamic_motion_expr(idx, frames)

    style = (
        "FontName=DejaVu Sans,FontSize=18,Bold=1,"
        "PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BackColour=&H80000000,"
        "BorderStyle=1,Outline=3,Shadow=1,Alignment=2,MarginV=115"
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
        generate_roblox_image(hf_client, scene.visual_prompt, png, width, height)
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
