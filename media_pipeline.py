from __future__ import annotations

import asyncio
import gc
import json
import math
import os
import re
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from PIL import Image, ImageDraw, ImageFont

from swarm_engine import SwarmEngine, extract_json_safe

VALID_MOTIONS = ("zoom_in", "zoom_out", "pan_left", "pan_right")
VOICES = {
    "male": "hi-IN-MadhurNeural",
    "female": "hi-IN-SwaraNeural",
}


@dataclass
class RenderConfig:
    topic_or_script: str
    mode: str = "topic"
    title: str = "MYRA Hindi Story"
    aspect_ratio: str = "16:9"
    voice_gender: str = "male"
    voice_rate: str = "+0%"
    target_scenes: int = 8
    max_agents: int = 5
    use_gpu_images: bool = True
    hf_model_id: str = field(
        default_factory=lambda: os.getenv("HF_MODEL_ID", "stable-diffusion-v1-5/stable-diffusion-v1-5")
    )
    style_prefix: str = "anime manhwa illustration, dramatic cinematic lighting, crisp line art, high detail"
    negative_prompt: str = "blurry, deformed hands, extra limbs, watermark, text, logo, low quality"
    inference_steps: int = 20
    guidance_scale: float = 7.0
    seed: int = 42
    fps: int = 24
    burn_subtitles: bool = False
    bgm_path: str = ""
    bgm_volume: float = 0.10
    output_dir: str = "myra_outputs"
    job_id: str = ""

    def dimensions(self) -> tuple[int, int, int, int]:
        if self.aspect_ratio == "9:16":
            return (432, 768, 720, 1280)
        return (768, 432, 1280, 720)


def _run_cmd(cmd: list[str], cwd: Path | None = None, timeout: int = 600) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            check=True,
            timeout=timeout,
        )
    except subprocess.CalledProcessError as exc:
        err_tail = (exc.stderr or exc.stdout or "")[-700:]
        raise RuntimeError(f"Command failed ({cmd[0]}): {err_tail}") from exc


def detect_gpu_info() -> dict[str, Any]:
    info: dict[str, Any] = {"cuda_available": False, "gpu_name": "CPU", "vram_gb": 0.0, "nvenc": False}
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["cuda_available"] = True
            info["gpu_name"] = props.name
            info["vram_gb"] = round(props.total_memory / (1024 ** 3), 2)
    except Exception:
        pass
    info["nvenc"] = detect_nvenc()
    return info


def detect_nvenc() -> bool:
    if not shutil.which("ffmpeg"):
        return False
    try:
        enc = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=15)
        if "h264_nvenc" not in (enc.stdout or ""):
            return False
        probe = subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "color=c=black:s=256x256:d=0.2",
                "-c:v", "h264_nvenc", "-f", "null", "-",
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        return probe.returncode == 0
    except Exception:
        return False


def find_hindi_font_file() -> str | None:
    if shutil.which("fc-match"):
        try:
            res = subprocess.run(
                ["fc-match", "-f", "%{file}", "Noto Sans Devanagari"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            p = res.stdout.strip()
            if p and Path(p).exists() and ("Noto" in p or "Devanagari" in p or "Lohit" in p):
                return p
        except Exception:
            pass
    for candidate in (
        "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
        "/usr/share/fonts/truetype/lohit-devanagari/Lohit-Devanagari.ttf",
    ):
        if Path(candidate).exists():
            return candidate
    return None


def clean_for_tts(text: str) -> str:
    cleaned = re.sub(r"[*_`#>]+", " ", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def split_hindi_script(script: str, max_chars: int = 220) -> list[dict[str, str]]:
    text = clean_for_tts(script.replace("\r\n", "\n"))
    if not text:
        raise ValueError("Script text is empty.")

    parts = [p.strip() for p in re.split(r"(?<=[।.!?])\s+|\n+", text) if p.strip()]
    chunks: list[str] = []
    buf = ""

    for part in parts:
        if len(part) > int(max_chars * 1.6):
            if buf:
                chunks.append(buf)
                buf = ""
            words = part.split()
            sub = ""
            for w in words:
                if len(sub) + len(w) + 1 <= max_chars:
                    sub = f"{sub} {w}".strip()
                else:
                    if sub:
                        chunks.append(sub)
                    sub = w
            if sub:
                chunks.append(sub)
            continue

        if len(buf) + len(part) + 1 <= max_chars:
            buf = f"{buf} {part}".strip()
        else:
            if buf:
                chunks.append(buf)
            buf = part
    if buf:
        chunks.append(buf)

    scenes: list[dict[str, str]] = []
    for i, chunk in enumerate(chunks):
        scenes.append(
            {
                "scene_no": str(i + 1),
                "narration_hi": chunk,
                "visual_prompt": (
                    f"dramatic anime story scene illustrating mood and suspense, scene {i + 1}, "
                    "expressive characters, detailed atmospheric background, cinematic composition"
                ),
                "camera_motion": VALID_MOTIONS[i % len(VALID_MOTIONS)],
            }
        )
    return scenes


async def build_scenes_via_swarm(cfg: RenderConfig, engine: SwarmEngine) -> tuple[str, list[dict[str, str]], dict[str, Any]]:
    target = max(1, min(60, cfg.target_scenes))
    task = (
        f"Hindi YouTube anime story video script aur storyboard banao.\n"
        f"Topic: {cfg.topic_or_script}\n"
        f"Target scenes: {target}\n"
        "Use hindi storytelling aur video anime production specialists. "
        "Keep narration engaging, natural conversational Hindi (Devanagari script), "
        "each scene 2-3 punchy sentences (~160-240 characters). "
        "Maintain consistent character look across visual_prompt (English prompts). "
        "Return STRICT JSON ONLY with this exact schema:\n"
        '{"title":"...","character_anchor":"short consistent English look description",'
        '"scenes":[{"scene_no":1,"narration_hi":"...","visual_prompt":"...","camera_motion":"zoom_in"}]}'
    )
    res = await engine.run(task=task, max_agents=cfg.max_agents, plan_only=False, run_qa=True, fix_rounds=1)
    parsed = extract_json_safe(res.get("final_output", ""))

    if parsed and isinstance(parsed.get("scenes"), list) and parsed["scenes"]:
        title = str(parsed.get("title") or cfg.title).strip()
        anchor = str(parsed.get("character_anchor") or "").strip()
        scenes: list[dict[str, str]] = []
        for idx, item in enumerate(parsed["scenes"]):
            if not isinstance(item, dict):
                continue
            narration = clean_for_tts(str(item.get("narration_hi") or ""))
            if not narration:
                continue
            vprompt = str(item.get("visual_prompt") or "cinematic anime scene").strip()
            if anchor and anchor.lower() not in vprompt.lower():
                vprompt = f"{anchor}, {vprompt}"
            motion = str(item.get("camera_motion") or "").strip().lower()
            if motion not in VALID_MOTIONS:
                motion = VALID_MOTIONS[idx % len(VALID_MOTIONS)]
            scenes.append(
                {
                    "scene_no": str(idx + 1),
                    "narration_hi": narration,
                    "visual_prompt": vprompt,
                    "camera_motion": motion,
                }
            )
        if scenes:
            return title, scenes, {
                "selected_agents": res.get("selected_agents", []),
                "qa": res.get("qa", {}),
            }

    fallback_scenes = split_hindi_script(res.get("final_output", ""))
    return cfg.title, fallback_scenes, {
        "selected_agents": res.get("selected_agents", []),
        "qa": res.get("qa", {}),
        "note": "Used sentence-split fallback because swarm output was not strict JSON.",
    }


async def synthesize_hindi_tts(text: str, out_mp3: Path, voice: str, rate: str = "+0%", retries: int = 3) -> None:
    import edge_tts

    cleaned = clean_for_tts(text)
    if not cleaned:
        raise ValueError("Empty text passed to TTS.")

    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            comm = edge_tts.Communicate(text=cleaned, voice=voice, rate=rate)
            await comm.save(str(out_mp3))
            if out_mp3.exists() and out_mp3.stat().st_size > 800:
                return
            raise RuntimeError("TTS saved empty audio file.")
        except Exception as exc:
            last_err = exc
            if attempt < retries - 1:
                await asyncio.sleep(2 ** attempt)
    raise RuntimeError(f"edge-tts failed after {retries} attempts: {last_err}")


def probe_duration(media_path: Path) -> float:
    res = _run_cmd(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(media_path),
        ],
        timeout=30,
    )
    return max(0.5, float(res.stdout.strip()))


def _fmt_srt(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    h, rem = divmod(ms_total, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1_000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _fmt_ass(seconds: float) -> str:
    cs_total = max(0, int(round(seconds * 100)))
    h, rem = divmod(cs_total, 360_000)
    m, rem = divmod(rem, 6_000)
    s, cs = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def write_subtitles(entries: list[tuple[float, float, str]], work_dir: Path, out_w: int, out_h: int) -> tuple[Path, Path]:
    srt_path = work_dir / "captions.srt"
    ass_path = work_dir / "captions.ass"

    srt_blocks = []
    for i, (st, en, text) in enumerate(entries, start=1):
        srt_blocks.append(f"{i}\n{_fmt_srt(st)} --> {_fmt_srt(en)}\n{text.strip()}\n")
    srt_path.write_text("\n".join(srt_blocks), encoding="utf-8")

    font_size = 38 if out_w > out_h else 34
    margin_v = 48 if out_w > out_h else 160
    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {out_w}\n"
        f"PlayResY: {out_h}\n"
        "WrapStyle: 1\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
        "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,Noto Sans Devanagari,{font_size},&H00FFFFFF,&H0000FFFF,&H00000000,&H64000000,"
        f"-1,0,0,0,100,100,0,0,1,3,1,2,40,40,{margin_v},1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    ass_lines = []
    for st, en, text in entries:
        safe_txt = text.strip().replace("{", "(").replace("}", ")").replace("\n", "\\N")
        ass_lines.append(f"Dialogue: 0,{_fmt_ass(st)},{_fmt_ass(en)},Default,,0,0,0,,{safe_txt}")
    ass_path.write_text(header + "\n".join(ass_lines) + "\n", encoding="utf-8")
    return srt_path, ass_path


class SceneImageGenerator:
    def __init__(self, cfg: RenderConfig, log_cb: Callable[[str], None]) -> None:
        self.cfg = cfg
        self.log = log_cb
        self.pipe: Any = None
        self.torch: Any = None
        self.device: str = "cpu"
        self.font_path: str | None = find_hindi_font_file()

    def load_if_needed(self) -> None:
        if not self.cfg.use_gpu_images or self.pipe is not None:
            return
        try:
            import torch
            from diffusers import StableDiffusionPipeline

            if not torch.cuda.is_available():
                self.log("CUDA GPU नहीं मिला; तेज़ stylized anime-card फॉलबैक इस्तेमाल होगा।")
                self.cfg.use_gpu_images = False
                return

            self.torch = torch
            self.device = "cuda"
            self.log(f"GPU इमेज मॉडल लोड हो रहा है: {self.cfg.hf_model_id}")
            self.pipe = StableDiffusionPipeline.from_pretrained(
                self.cfg.hf_model_id,
                torch_dtype=torch.float16,
            )
            self.pipe.enable_attention_slicing()
            if hasattr(self.pipe, "enable_vae_slicing"):
                self.pipe.enable_vae_slicing()
            self.pipe = self.pipe.to("cuda")
            self.log("GPU इमेज मॉडल तैयार है।")
        except Exception as exc:
            self.log(f"Diffusers लोड नहीं हुआ ({exc}); anime-card फॉलबैक पर स्विच कर रहे हैं।")
            self.cfg.use_gpu_images = False
            self.pipe = None

    def _fallback_card(self, scene_idx: int, total: int, width: int, height: int, out_png: Path) -> None:
        palettes = [
            ((13, 19, 38), (58, 28, 92), (56, 189, 248)),
            ((24, 15, 36), (92, 34, 62), (251, 146, 60)),
            ((10, 29, 34), (20, 74, 82), (52, 211, 153)),
            ((20, 20, 32), (48, 52, 102), (167, 139, 250)),
        ]
        c1, c2, accent = palettes[scene_idx % len(palettes)]
        img = Image.new("RGB", (width, height), c1)
        draw = ImageDraw.Draw(img)

        for y in range(height):
            t = y / max(1, height - 1)
            r = int(c1[0] + (c2[0] - c1[0]) * t)
            g = int(c1[1] + (c2[1] - c1[1]) * t)
            b = int(c1[2] + (c2[2] - c1[2]) * t)
            draw.line([(0, y), (width, y)], fill=(r, g, b))

        cx, cy = width // 2, int(height * 0.48)
        rad = min(width, height) // 3
        for k in range(4, 0, -1):
            rr = int(rad * (0.45 + 0.18 * k))
            draw.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), outline=accent, width=2)
        draw.rectangle((24, 24, width - 24, height - 24), outline=accent, width=3)

        badge = f"MYRA SCENE {scene_idx + 1:02d} / {total:02d}"
        try:
            font = ImageFont.truetype(self.font_path, max(20, width // 26)) if self.font_path else ImageFont.load_default()
        except Exception:
            font = ImageFont.load_default()
        draw.text((48, 42), badge, fill=(241, 245, 249), font=font)
        img.save(out_png)

    def generate(self, prompt: str, scene_idx: int, total: int, out_png: Path) -> None:
        gen_w, gen_h, _, _ = self.cfg.dimensions()
        if not self.cfg.use_gpu_images:
            self._fallback_card(scene_idx, total, gen_w, gen_h, out_png)
            return

        self.load_if_needed()
        if self.pipe is None:
            self._fallback_card(scene_idx, total, gen_w, gen_h, out_png)
            return

        full_prompt = f"{self.cfg.style_prefix}, {prompt}"
        generator = self.torch.Generator(device=self.device).manual_seed(self.cfg.seed + scene_idx)
        try:
            result = self.pipe(
                prompt=full_prompt,
                negative_prompt=self.cfg.negative_prompt,
                width=gen_w,
                height=gen_h,
                num_inference_steps=max(10, min(40, self.cfg.inference_steps)),
                guidance_scale=self.cfg.guidance_scale,
                generator=generator,
            )
            result.images[0].save(out_png)
        except Exception as exc:
            self.log(f"सीन {scene_idx + 1} GPU इमेज एरर ({exc}); फॉलबैक कार्ड बना रहे हैं।")
            self._fallback_card(scene_idx, total, gen_w, gen_h, out_png)
        finally:
            if self.torch is not None and self.torch.cuda.is_available() and (scene_idx + 1) % 4 == 0:
                self.torch.cuda.empty_cache()

    def close(self) -> None:
        if self.pipe is not None:
            del self.pipe
            self.pipe = None
        gc.collect()
        if self.torch is not None and self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()


def render_scene_clip(
    image_path: Path,
    audio_path: Path,
    out_mp4: Path,
    duration: float,
    out_w: int,
    out_h: int,
    fps: int,
    motion: str,
    use_nvenc: bool,
) -> None:
    frames = max(2, math.ceil(duration * fps) + 2)
    denom = max(1, frames - 1)
    up_w = (int(out_w * 1.25) // 2) * 2
    up_h = (int(out_h * 1.25) // 2) * 2

    if motion == "zoom_out":
        zp = f"zoompan=z='max(1.12-0.12*(on/{denom}),1.0)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={frames}:s={out_w}x{out_h}:fps={fps}"
    elif motion == "pan_left":
        zp = f"zoompan=z='1.12':x='(iw-iw/zoom)*(1-on/{denom})':y='ih/2-(ih/zoom/2)':d={frames}:s={out_w}x{out_h}:fps={fps}"
    elif motion == "pan_right":
        zp = f"zoompan=z='1.12':x='(iw-iw/zoom)*(on/{denom})':y='ih/2-(ih/zoom/2)':d={frames}:s={out_w}x{out_h}:fps={fps}"
    else:
        zp = f"zoompan=z='min(1.0+0.12*(on/{denom}),1.12)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={frames}:s={out_w}x{out_h}:fps={fps}"

    vf = f"scale={up_w}:{up_h}:force_original_aspect_ratio=increase,crop={up_w}:{up_h},{zp},format=yuv420p"
    vcodec = "h264_nvenc" if use_nvenc else "libx264"
    vparams = ["-preset", "p4", "-cq", "23"] if use_nvenc else ["-preset", "veryfast", "-crf", "23"]

    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(image_path),
        "-i", str(audio_path),
        "-vf", vf,
        "-t", f"{duration:.3f}",
        "-shortest",
        "-c:v", vcodec, *vparams,
        "-pix_fmt", "yuv420p",
        "-r", str(fps),
        "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2",
        str(out_mp4),
    ]
    _run_cmd(cmd, timeout=300)


def _concat_and_finalize(
    scene_mp4s: list[Path],
    work_dir: Path,
    final_mp4: Path,
    cfg: RenderConfig,
    use_nvenc: bool,
) -> None:
    concat_txt = work_dir / "concat.txt"
    lines = []
    for p in scene_mp4s:
        escaped = str(p.resolve()).replace("'", "'\\''")
        lines.append(f"file '{escaped}'")
    concat_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")

    raw_merged = work_dir / "merged_raw.mp4"
    _run_cmd(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "concat", "-safe", "0", "-i", str(concat_txt),
            "-c", "copy",
            str(raw_merged),
        ],
        timeout=600,
    )

    has_bgm = bool(cfg.bgm_path and Path(cfg.bgm_path).exists())
    if not cfg.burn_subtitles and not has_bgm:
        shutil.move(str(raw_merged), str(final_mp4))
        _run_cmd(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(final_mp4),
                "-c", "copy", "-movflags", "+faststart",
                str(work_dir / "fast.mp4"),
            ],
            timeout=300,
        )
        shutil.move(str(work_dir / "fast.mp4"), str(final_mp4))
        return

    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", "merged_raw.mp4"]
    if has_bgm:
        cmd.extend(["-stream_loop", "-1", "-i", str(Path(cfg.bgm_path).resolve())])
        vol = max(0.02, min(0.4, cfg.bgm_volume))
        cmd.extend(
            [
                "-filter_complex",
                f"[0:a]volume=1.0[voice];[1:a]volume={vol:.2f}[bg];[voice][bg]amix=inputs=2:duration=first:dropout_transition=2[aout]",
                "-map", "0:v", "-map", "[aout]",
            ]
        )

    if cfg.burn_subtitles:
        vcodec = "h264_nvenc" if use_nvenc else "libx264"
        vparams = ["-preset", "p4", "-cq", "23"] if use_nvenc else ["-preset", "veryfast", "-crf", "23"]
        cmd.extend(["-vf", "ass=captions.ass", "-c:v", vcodec, *vparams, "-pix_fmt", "yuv420p", "-r", str(cfg.fps)])
    else:
        cmd.extend(["-c:v", "copy"])

    cmd.extend(["-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2", "-movflags", "+faststart", str(final_mp4.resolve())])
    _run_cmd(cmd, cwd=work_dir, timeout=1200)


async def run_story_video_job(
    cfg: RenderConfig,
    engine: SwarmEngine | None = None,
    progress_cb: Callable[[int, str, str], None] | None = None,
) -> dict[str, Any]:
    def update(pct: int, stage: str, msg: str) -> None:
        if progress_cb:
            progress_cb(pct, stage, msg)

    started = time.time()
    job_slug = cfg.job_id or f"job_{int(started)}"
    work_dir = Path(cfg.output_dir) / job_slug
    scenes_dir = work_dir / "scenes"
    scenes_dir.mkdir(parents=True, exist_ok=True)

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RuntimeError("ffmpeg/ffprobe नहीं मिला। Colab सेल 1 चलाएं।")

    use_nvenc = detect_nvenc()
    _, _, out_w, out_h = cfg.dimensions()
    voice = VOICES.get(cfg.voice_gender, VOICES["male"])

    update(5, "planning", "मायरा 2,000-एजेंट स्वॉर्म से स्टोरी और सीन तैयार हो रहे हैं...")
    meta: dict[str, Any] = {}
    scenes_json_path = work_dir / "scenes.json"

    if scenes_json_path.exists():
        saved = json.loads(scenes_json_path.read_text(encoding="utf-8"))
        story_title = saved.get("title", cfg.title)
        scenes = saved.get("scenes", [])
        meta = saved.get("meta", {})
        update(12, "planning", f"सेव किया हुआ स्क्रिप्ट चेकपॉइंट मिला ({len(scenes)} सीन)।")
    elif cfg.mode == "topic" and engine is not None and engine.api_key and engine.model:
        story_title, scenes, meta = await build_scenes_via_swarm(cfg, engine)
        scenes_json_path.write_text(
            json.dumps({"title": story_title, "scenes": scenes, "meta": meta, "config": asdict(cfg)}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    else:
        story_title = cfg.title
        scenes = split_hindi_script(cfg.topic_or_script)
        meta = {"note": "Direct script split mode (no LLM API call)."}
        scenes_json_path.write_text(
            json.dumps({"title": story_title, "scenes": scenes, "meta": meta, "config": asdict(cfg)}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    if not scenes:
        raise RuntimeError("कोई मान्य सीन तैयार नहीं हुआ।")

    total = len(scenes)
    img_gen = SceneImageGenerator(cfg, log_cb=lambda m: update(min(80, 15), "assets", m))
    scene_mp4s: list[Path] = []
    sub_entries: list[tuple[float, float, str]] = []
    cursor = 0.0

    try:
        for i, sc in enumerate(scenes):
            pct = 15 + int((i / total) * 68)
            mp3_p = scenes_dir / f"scene_{i + 1:04d}.mp3"
            png_p = scenes_dir / f"scene_{i + 1:04d}.png"
            mp4_p = scenes_dir / f"scene_{i + 1:04d}.mp4"

            if not mp3_p.exists():
                update(pct, "voice", f"सीन {i + 1}/{total}: हिंदी वॉइसओवर बन रहा है...")
                await synthesize_hindi_tts(sc["narration_hi"], mp3_p, voice=voice, rate=cfg.voice_rate)

            dur = probe_duration(mp3_p)
            sub_entries.append((cursor, cursor + dur, sc["narration_hi"]))
            cursor += dur

            if mp4_p.exists() and mp4_p.stat().st_size > 10_000:
                update(pct, "resume", f"सीन {i + 1}/{total}: पहले से रेंडर है, स्किप किया।")
                scene_mp4s.append(mp4_p)
                continue

            if not png_p.exists():
                update(pct, "image", f"सीन {i + 1}/{total}: इमेज तैयार हो रही है...")
                img_gen.generate(sc["visual_prompt"], i, total, png_p)

            update(pct, "render", f"सीन {i + 1}/{total}: वीडियो क्लिप रेंडर ({'NVENC' if use_nvenc else 'libx264'})...")
            render_scene_clip(
                image_path=png_p,
                audio_path=mp3_p,
                out_mp4=mp4_p,
                duration=dur,
                out_w=out_w,
                out_h=out_h,
                fps=cfg.fps,
                motion=sc.get("camera_motion", "zoom_in"),
                use_nvenc=use_nvenc,
            )
            scene_mp4s.append(mp4_p)
    finally:
        img_gen.close()

    update(88, "subtitles", "सिंक्ड .srt और .ass सबटाइटल्स बन रहे हैं...")
    srt_path, ass_path = write_subtitles(sub_entries, work_dir, out_w, out_h)

    update(93, "merge", "सभी सीन जोड़कर फाइनल MP4 बनाया जा रहा है...")
    final_mp4 = work_dir / "final_video.mp4"
    _concat_and_finalize(scene_mp4s, work_dir, final_mp4, cfg, use_nvenc=use_nvenc)

    elapsed = round(time.time() - started, 1)
    size_mb = round(final_mp4.stat().st_size / (1024 * 1024), 2)
    update(100, "done", f"पूरा हुआ! {total} सीन, {round(cursor, 1)}s वीडियो ({size_mb} MB) — {elapsed}s में तैयार।")

    return {
        "title": story_title,
        "scenes_count": total,
        "duration_sec": round(cursor, 2),
        "size_mb": size_mb,
        "video_path": str(final_mp4),
        "srt_path": str(srt_path),
        "ass_path": str(ass_path),
        "encoder": "h264_nvenc" if use_nvenc else "libx264",
        "elapsed_sec": elapsed,
        "swarm_meta": meta,
    }
