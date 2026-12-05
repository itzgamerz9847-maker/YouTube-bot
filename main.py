import asyncio
import json
import os
import subprocess
import textwrap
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

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=EpisodePlan,
            temperature=0.85,
        ),
    )
    return EpisodePlan.model_validate_json(response.text)


async def generate_tts(text: str, mp3_path: str, srt_path: str):
    communicate = edge_tts.Communicate(text, VOICE, rate="+6%")
    submaker = edge_tts.SubMaker()
    with open(mp3_path,
    
