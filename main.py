import os
import re
import uuid
import json
import base64
import subprocess
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from youtube_transcript_api import YouTubeTranscriptApi
from google import genai
import edge_tts
from gtts import gTTS

app = FastAPI(title="Cinema AI Studio PRO+ Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

WORK_DIR = Path("jobs")
WORK_DIR.mkdir(exist_ok=True)
JOBS = {}

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

VOICE_MAP = {
    ("my", "male"): "my-MM-ThihaNeural",
    ("my", "female"): "my-MM-NilarNeural",
    ("my", "deep"): "my-MM-ThihaNeural",
    ("my", "soft"): "my-MM-NilarNeural",
    ("my", "doc"): "my-MM-ThihaNeural",
    ("en", "male"): "en-US-GuyNeural",
    ("en", "female"): "en-US-JennyNeural",
    ("en", "deep"): "en-US-ChristopherNeural",
    ("en", "soft"): "en-US-AriaNeural",
    ("en", "doc"): "en-US-EricNeural",
    ("th", "male"): "th-TH-NiwatNeural",
    ("th", "female"): "th-TH-PremwadeeNeural",
    ("th", "deep"): "th-TH-NiwatNeural",
    ("th", "soft"): "th-TH-AcharaNeural",
    ("th", "doc"): "th-TH-NiwatNeural",
}


class AnalyzeLinkRequest(BaseModel):
    source_url: str
    language: str = "my"
    duration_sec: int = 180


class SceneItem(BaseModel):
    narration: str
    visual_prompt: str


class SubtitleConfig(BaseModel):
    position: str = "bottom"
    color: str = "#ffffff"
    font_size: int = 28
    background: bool = True


class BlurConfig(BaseModel):
    mode: str = "bg-blur"
    strength: int = 12


class CopyrightSafeConfig(BaseModel):
    original_visuals: bool = True
    tempo_shift: bool = True
    color_mirror: bool = True


class WatermarkConfig(BaseModel):
    text: str = "Cinema AI Studio PRO+"
    position: str = "top-right"
    opacity: float = 0.8
    logo_size: int = 90
    logo_base64: Optional[str] = None


class GenerateVideoRequest(BaseModel):
    scenes: List[SceneItem]
    language: str = "my"
    voice: str = "male"
    resolution: str = "720p"
    aspect_ratio: str = "both"
    bgm: str = "none"
    copyright_safe: CopyrightSafeConfig = CopyrightSafeConfig()
    subtitle: SubtitleConfig = SubtitleConfig()
    blur: BlurConfig = BlurConfig()
    watermark: WatermarkConfig = WatermarkConfig()


def extract_youtube_id(url: str) -> Optional[str]:
    m = re.search(r"(?:v=|shorts/|youtu\.be/)([A-Za-z0-9_-]{11})", url)
    return m.group(1) if m else None


def check_ffmpeg() -> bool:
    try:
        subprocess.run(["ffmpeg", "-version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        return True
    except Exception:
        return False


def get_audio_duration(audio_path: Path) -> float:
    try:
        probe = subprocess.run([
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(audio_path)
        ], capture_output=True, text=True, check=True)
        return max(2.0, float(probe.stdout.strip()))
    except Exception:
        return 4.0


async def synthesize_voice(text: str, language: str, voice_style: str, out_path: Path):
    clean_text = (text or "").strip() or "Scene"
    voice_name = VOICE_MAP.get((language, voice_style), "my-MM-ThihaNeural")

    try:
        comm = edge_tts.Communicate(clean_text, voice_name)
        await comm.save(str(out_path))
        if out_path.exists() and out_path.stat().st_size > 1000:
            return
    except Exception:
        pass

    try:
        gtts_lang = {"my": "my", "en": "en", "th": "th"}.get(language, "en")
        tts = gTTS(text=clean_text, lang=gtts_lang)
        tts.save(str(out_path))
        if out_path.exists() and out_path.stat().st_size > 1000:
            return
    except Exception:
        pass

    subprocess.run([
        "ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono",
        "-t", "4", "-q:a", "9", "-acodec", "libmp3lame", str(out_path)
    ], check=True)


def generate_3_thumbnails(analysis_id: str, thumb_prompts: List[str]) -> List[dict]:
    thumb_dir = WORK_DIR / f"thumbs_{analysis_id}"
    thumb_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for idx, prompt in enumerate(thumb_prompts[:3]):
        out_path = thumb_dir / f"thumb_{idx}.png"
        url = None
        if client:
            try:
                img_res = client.models.generate_images(
                    model="imagen-3.0-generate-002",
                    prompt=prompt,
                    config={"number_of_images": 1, "aspect_ratio": "16:9"},
                )
                with open(out_path, "wb") as f:
                    f.write(img_res.generated_images[0].image.image_bytes)
                url = f"/api/thumbnails/{analysis_id}/{idx}"
            except Exception:
                url = None
        results.append({"prompt": prompt, "url": url})
    return results


@app.get("/health")
def health():
    return {
        "status": "ok",
        "ffmpeg": check_ffmpeg(),
        "gemini_configured": bool(GEMINI_API_KEY),
    }


@app.get("/api/thumbnails/{analysis_id}/{idx}")
def get_thumbnail(analysis_id: str, idx: int):
    path = WORK_DIR / f"thumbs_{analysis_id}" / f"thumb_{idx}.png"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Thumbnail not found")
    return FileResponse(path, media_type="image/png", filename=f"thumbnail_{idx+1}.png")


@app.post("/api/analyze-link")
async def analyze_link(req: AnalyzeLinkRequest):
    if not client:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY is not configured on backend.")

    url = req.source_url.strip()
    transcript_text = ""
    yt_id = extract_youtube_id(url)

    if yt_id:
        try:
            ytt = YouTubeTranscriptApi()
            transcript_list = ytt.fetch(yt_id)
            transcript_text = " ".join([t.text for t in transcript_list])[:15000]
        except Exception:
            transcript_text = ""

    if not transcript_text:
        try:
            proc = subprocess.run(
                ["yt-dlp", "--dump-json", "--no-playlist", url],
                capture_output=True, text=True, timeout=25
            )
            if proc.returncode == 0 and proc.stdout:
                meta = json.loads(proc.stdout)
                title = meta.get("title", "")
                desc = meta.get("description", "")
                transcript_text = f"Title: {title}\nDescription: {desc}"[:12000]
        except Exception:
            transcript_text = ""

    if not transcript_text.strip():
        raise HTTPException(
            status_code=422,
            detail="Could not extract transcript or public info from this link. Please upload the MP4 file directly."
        )

    lang_name = {"my": "Burmese", "en": "English", "th": "Thai"}.get(req.language, "Burmese")
    scene_count = max(5, round(req.duration_sec / 18))
    prompt = f"""
You are a copyright-safe transformative video recap scriptwriter.
Based on the source below, write a 100% ORIGINAL {lang_name} recap script (DO NOT copy sentences verbatim; paraphrase and summarize in an engaging storytelling style) lasting ~{req.duration_sec} seconds.
Return a JSON object with:
1. "titles": array of 3 catchy viral {lang_name} video title suggestions
2. "thumbnail_prompts": array of 3 dramatic English 16:9 original Hybrid 3D thumbnail prompts (no copyrighted logos/text)
3. "scenes": array of {scene_count} objects with "narration" ({lang_name} voiceover) and "visual_prompt" (English original Hybrid 3D Animation scene)

Source:
{transcript_text}
"""
    resp = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config={"response_mime_type": "application/json"},
    )
    parsed = json.loads(resp.text)
    analysis_id = uuid.uuid4().hex[:10]
    thumbs = generate_3_thumbnails(analysis_id, parsed.get("thumbnail_prompts", []))
    return {
        "analysis_id": analysis_id,
        "titles": parsed.get("titles", []),
        "thumbnails": thumbs,
        "scenes": parsed.get("scenes", []),
    }


@app.post("/api/analyze-upload")
async def analyze_upload(
    file: UploadFile = File(...),
    language: str = Form("my"),
    duration_sec: int = Form(180),
):
    if not client:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY is not configured on backend.")
    tmp_path = WORK_DIR / f"upload_{uuid.uuid4().hex}_{file.filename}"
    with open(tmp_path, "wb") as f:
        f.write(await file.read())
    try:
        uploaded = client.files.upload(file=str(tmp_path))
        lang_name = {"my": "Burmese", "en": "English", "th": "Thai"}.get(language, "Burmese")
        scene_count = max(5, round(duration_sec / 18))
        prompt = f"""
Watch this video and write a 100% ORIGINAL transformative {lang_name} recap script (do not copy original dialogue verbatim) lasting ~{duration_sec} seconds.
Return a JSON object with:
1. "titles": 3 catchy viral {lang_name} title suggestions
2. "thumbnail_prompts": 3 English 16:9 original Hybrid 3D thumbnail prompts
3. "scenes": {scene_count} objects with "narration" ({lang_name}) and "visual_prompt" (English original Hybrid 3D Animation)
"""
        resp = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[uploaded, prompt],
            config={"response_mime_type": "application/json"},
        )
        parsed = json.loads(resp.text)
        analysis_id = uuid.uuid4().hex[:10]
        thumbs = generate_3_thumbnails(analysis_id, parsed.get("thumbnail_prompts", []))
        return {
            "analysis_id": analysis_id,
            "titles": parsed.get("titles", []),
            "thumbnails": thumbs,
            "scenes": parsed.get("scenes", []),
        }
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def render_ratio_mp4(
    job_dir: Path,
    req: GenerateVideoRequest,
    ratio: str,
    audio_files: List[Path],
    image_files: List[Path],
    durations: List[float],
    logo_path: Optional[Path],
) -> Path:
    if ratio == "9:16":
        w, h = (720, 1280) if req.resolution == "720p" else (1080, 1920)
        tag = "916"
    else:
        w, h = (1280, 720) if req.resolution == "720p" else (1920, 1080)
        tag = "169"

    clip_paths = []
    for idx, (img, aud, dur) in enumerate(zip(image_files, audio_files, durations)):
        frames = int(dur * 25)
        clip_path = job_dir / f"clip_{tag}_{idx}.mp4"

        vf_parts = [
            f"scale={w*2}:{h*2}:force_original_aspect_ratio=increase,crop={w*2}:{h*2}",
            f"zoompan=z='min(zoom+0.001,1.15)':d={frames}:s={w}x{h}:fps=25",
        ]
        if req.copyright_safe.color_mirror:
            vf_parts.append("hflip,eq=contrast=1.04:saturation=1.06")
        if req.blur.mode != "none" and req.blur.strength > 0:
            vf_parts.append(f"boxblur={min(req.blur.strength, 20)}:1")
        if req.copyright_safe.tempo_shift:
            vf_parts.append("setpts=PTS/1.04")
        vf_parts.append("format=yuv420p")

        af_args = ["-af", "atempo=1.04"] if req.copyright_safe.tempo_shift else []

        subprocess.run([
            "ffmpeg", "-y", "-loop", "1", "-i", str(img), "-i", str(aud),
            "-vf", ",".join(vf_parts), *af_args, "-c:v", "libx264", "-c:a", "aac",
            "-shortest", "-pix_fmt", "yuv420p", str(clip_path)
        ], check=True)
        clip_paths.append(clip_path)

    concat_file = job_dir / f"concat_{tag}.txt"
    with open(concat_file, "w") as f:
        for p in clip_paths:
            f.write(f"file '{p.resolve()}'\n")

    final_mp4 = job_dir / f"final_{tag}.mp4"
    wm_text = req.watermark.text.replace("'", "")
    pos_map = {
        "top-right": "x=w-tw-20:y=20",
        "top-left": "x=20:y=20",
        "bottom-right": "x=w-tw-20:y=h-th-20",
        "bottom-left": "x=20:y=h-th-20",
    }
    xy = pos_map.get(req.watermark.position, "x=w-tw-20:y=20")
    drawtext = f"drawtext=text='{wm_text}':fontcolor=white@{req.watermark.opacity}:fontsize=24:{xy}"

    if logo_path and logo_path.exists():
        logo_xy = {
            "top-right": "W-w-20:20",
            "top-left": "20:20",
            "bottom-right": "W-w-20:H-h-20",
            "bottom-left": "20:H-h-20",
        }.get(req.watermark.position, "W-w-20:20")
        fc = f"[1:v]scale={req.watermark.logo_size}:-1,format=rgba,colorchannelmixer=aa={req.watermark.opacity}[lg];[0:v][lg]overlay={logo_xy}"
        subprocess.run([
            "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_file),
            "-i", str(logo_path), "-filter_complex", fc,
            "-c:v", "libx264", "-c:a", "aac", str(final_mp4)
        ], check=True)
    else:
        subprocess.run([
            "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_file),
            "-vf", drawtext, "-c:v", "libx264", "-c:a", "aac", str(final_mp4)
        ], check=True)

    return final_mp4


async def run_video_pipeline(job_id: str, req: GenerateVideoRequest):
    job_dir = WORK_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    try:
        JOBS[job_id] = {"status": "processing", "stage": "Generating AI Voiceover & Original 3D Scenes...", "progress": 15}

        logo_path = None
        if req.watermark.logo_base64 and "," in req.watermark.logo_base64:
            b64 = req.watermark.logo_base64.split(",", 1)[1]
            logo_path = job_dir / "logo.png"
            with open(logo_path, "wb") as f:
                f.write(base64.b64decode(b64))

        audio_files, image_files, durations = [], [], []
        total = len(req.scenes)
        for idx, sc in enumerate(req.scenes):
            JOBS[job_id]["stage"] = f"Generating Voice & Image {idx + 1}/{total}..."
            JOBS[job_id]["progress"] = 15 + int((idx / max(total, 1)) * 45)

            audio_path = job_dir / f"voice_{idx}.mp3"
            await synthesize_voice(sc.narration, req.language, req.voice, audio_path)
            dur = get_audio_duration(audio_path)

            img_path = job_dir / f"scene_{idx}.png"
            generated_img = False
            if client:
                try:
                    img_res = client.models.generate_images(
                        model="imagen-3.0-generate-002",
                        prompt=sc.visual_prompt,
                        config={"number_of_images": 1, "aspect_ratio": "1:1"},
                    )
                    with open(img_path, "wb") as f:
                        f.write(img_res.generated_images[0].image.image_bytes)
                    generated_img = True
                except Exception:
                    generated_img = False

            if not generated_img:
                subprocess.run([
                    "ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=#130d24:s=1080x1080:d=1",
                    "-frames:v", "1", str(img_path)
                ], check=True)

            audio_files.append(audio_path)
            image_files.append(img_path)
            durations.append(dur)

        ratios = ["9:16", "16:9"] if req.aspect_ratio == "both" else [req.aspect_ratio]
        out_files = {}
        for r_idx, ratio in enumerate(ratios):
            JOBS[job_id]["stage"] = f"Rendering Copyright-Safe {ratio} MP4..."
            JOBS[job_id]["progress"] = 65 + (r_idx * 15)
            mp4 = render_ratio_mp4(job_dir, req, ratio, audio_files, image_files, durations, logo_path)
            out_files[ratio] = str(mp4)

        JOBS[job_id] = {"status": "completed", "stage": "Done", "progress": 100, "files": out_files}
    except Exception as e:
        JOBS[job_id] = {"status": "failed", "stage": "Error", "progress": 0, "error": str(e)}


@app.post("/api/generate-video")
async def generate_video(req: GenerateVideoRequest, background_tasks: BackgroundTasks):
    if not check_ffmpeg():
        raise HTTPException(status_code=500, detail="FFmpeg is not installed on the backend.")
    job_id = uuid.uuid4().hex[:12]
    JOBS[job_id] = {"status": "queued", "stage": "Queued...", "progress": 5}
    background_tasks.add_task(run_video_pipeline, job_id, req)
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found")
    return JOBS[job_id]


@app.get("/api/download/{job_id}/{ratio_tag}")
def download_video(job_id: str, ratio_tag: str):
    job = JOBS.get(job_id)
    ratio = "9:16" if ratio_tag == "916" else "16:9"
    if not job or job.get("status") != "completed" or ratio not in job.get("files", {}):
        raise HTTPException(status_code=404, detail="Video not ready")
    return FileResponse(job["files"][ratio], media_type="video/mp4", filename=f"cinema_recap_{ratio_tag}_{job_id}.mp4")
