import argparse
import json
import os
import re
import shutil
import tempfile
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageStat



# Compatibilidad con distintas versiones de Pillow
if hasattr(Image, "Resampling"):
    RESAMPLE = Image.Resampling.LANCZOS
else:
    RESAMPLE = Image.LANCZOS


# --- PDF 页眉样式（字体 / 字号可在脚本顶端统一调整）---
# 可选字体：msyh(微软雅黑) simsun(宋体) simhei(黑体) simkai(楷体)
#          arial segoe calibri verdana
HEADER_FONT_FAMILY = "msyh"   # 标题与作者的字体
HEADER_TITLE_SIZE = 64        # 标题字号，作者/链接按比例缩小
HEADER_HEIGHT_RATIO = 0.2     # 标题/作者占页面高度的比例（1=整页，0.1=10%）
HEADER_LINE_HEIGHT_RATIO = 1.2  # 标题/作者行高 = 字号 × 该比例（与前端 CSS line-height 一致）


# --- Bilibili support -----------------------------------------------------

import bili
import net_tls

VIDEO_FILE_EXTENSIONS = (".mp4", ".mkv", ".webm", ".mov", ".m4s")

# 缓存目录里那条音轨的文件名（导入 B 站视频时跟着下下来）+ 认得的音频扩展名。
# **音频扩展名不能落进 VIDEO_FILE_EXTENSIONS**：`find_video_file` 是按扩展名 glob 全目录的，
# 音频要是叫 `audio.m4s` / `audio.mp4`，就会被当成视频挑走（新下的音频 mtime 更新，必中）。
AUDIO_FILE_STEM = "audio"
AUDIO_FILE_EXTENSIONS = (".m4a", ".mp3", ".aac", ".flac", ".ogg", ".oga", ".opus", ".wav")
BILIBILI_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
_BILIBILI_BV_RE = re.compile(r"BV[0-9A-Za-z]{10}")
_BILIBILI_AV_RE = re.compile(r"\bav(\d+)\b", re.IGNORECASE)

# ⚠️ B 站相关请求**一律走 bili 模块的 curl_cffi 会话**（bili.bili_get / get_json /
# resolve_short_url）：标准库 urllib 的 TLS 指纹会被 B 站风控判定为脚本，直接返回
# `HTTP 412 Precondition Failed`（海外 IP 尤其明显，补齐 Cookie 与浏览器头也无效）。
#
# 下面这个 urllib opener 目前**没有调用方**，保留以备将来出现非 B 站的 urllib 请求：
# 它跳过系统代理（B 站可直连，走代理反而异常），并挂上 net_tls 的 HTTPSHandler
# ——默认 HTTPSHandler 用标准库 CA 路径，macOS/Homebrew 或打包环境下缺中间证书会报
# CERTIFICATE_VERIFY_FAILED。
_np_handlers = [urllib.request.ProxyHandler({})]
_np_tls_context = net_tls.ssl_context()
if _np_tls_context is not None:
    _np_handlers.append(urllib.request.HTTPSHandler(context=_np_tls_context))
_NO_PROXY_OPENER = urllib.request.build_opener(*_np_handlers)


@dataclass
class VideoMetadata:
    raw_title: Optional[str] = None
    display_title: Optional[str] = None
    channel: Optional[str] = None
    source_url: Optional[str] = None


@dataclass
class ExtractionOptions:
    sample_every_sec: float = 2.0
    crop_y_start_ratio: float = 0.0
    crop_y_end_ratio: float = 1.0
    crop_x_start_ratio: float = 0.0
    crop_x_end_ratio: float = 1.0
    hash_threshold: int = 16
    hash_size: int = 12
    diff_threshold: float = 0.010
    compare_window: int = 1
    debug_diffs: bool = False
    start_sec: float = 0.0
    end_sec: Optional[float] = None
    save_cleaned: bool = False
    band_half_width: int = 90
    min_band_pixels: int = 20
    target_tolerance: int = 48


@dataclass
class ExtractionStats:
    duration: float = 0.0
    start_sec: float = 0.0
    end_sec: float = 0.0
    frames_checked: int = 0
    duplicates_skipped: int = 0
    captures_kept: int = 0
    # 去重兜底：检查了很多帧却只留了 1~2 张时，自动用更敏感阈值重跑，
    # 并把“自动放宽”如实回报，让用户知道结果不是原阈值给的。
    dedup_fallback: bool = False
    dedup_fallback_threshold: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "duration": self.duration,
            "start_sec": self.start_sec,
            "end_sec": self.end_sec,
            "frames_checked": self.frames_checked,
            "duplicates_skipped": self.duplicates_skipped,
            "captures_kept": self.captures_kept,
            "dedup_fallback": self.dedup_fallback,
            "dedup_fallback_threshold": self.dedup_fallback_threshold,
        }


ProgressCallback = Callable[[str, ExtractionStats], None]


def clean_video_title(raw_title: Optional[str]) -> Optional[str]:
    if not raw_title:
        return None

    original = raw_title.strip()
    title = original

    title = re.sub(r"^\([^)]{1,100}\)\s*", "", title).strip()

    parts = re.split(r"\s+-\s+", title)
    if len(parts) > 1:
        suffix = " - ".join(parts[1:]).lower()
        descriptor_keywords = (
            "tab",
            "tabs",
            "lesson",
            "tutorial",
            "guitar",
            "cover",
            "sheet",
            "chord",
        )
        if any(keyword in suffix for keyword in descriptor_keywords):
            title = parts[0].strip()

    return title or original or None


def build_video_metadata(
    raw_title: Optional[str] = None,
    channel: Optional[str] = None,
    source_url: Optional[str] = None,
    title_override: Optional[str] = None,
    channel_override: Optional[str] = None,
) -> VideoMetadata:
    title_override = title_override.strip() if title_override else None
    channel_override = channel_override.strip() if channel_override else None
    raw_title = raw_title.strip() if raw_title else None
    channel = channel.strip() if channel else None

    return VideoMetadata(
        raw_title=raw_title,
        display_title=title_override or clean_video_title(raw_title),
        channel=channel_override or channel,
        source_url=source_url,
    )


def is_bilibili_url(value: str) -> bool:
    if not isinstance(value, str) or not value:
        return False
    host = urlparse(value).netloc.lower()
    return "bilibili.com" in host or "b23.tv" in host


def _resolve_url(url: str) -> str:
    """展开 b23.tv 短链，返回最终 URL。

    必须走 bili 的 curl_cffi 会话：urllib 的 TLS 指纹会被 B 站风控判为脚本并返回 412。
    """
    return bili.resolve_short_url(url)


def extract_bilibili_id(url: str) -> Tuple[Optional[str], Optional[int]]:
    """Extract a (bvid, aid) pair from a Bilibili URL, resolving short links."""
    host = urlparse(url).netloc.lower()
    if "b23.tv" in host:
        try:
            url = _resolve_url(url)
        except Exception:
            url = url

    match = _BILIBILI_BV_RE.search(url)
    if match:
        return match.group(0), None

    match = _BILIBILI_AV_RE.search(url)
    if match:
        return None, int(match.group(1))

    return None, None


def normalize_bilibili_url(value: str) -> str:
    """Turn a bare Bilibili id (BV…/av…) into a canonical video URL."""
    value = (value or "").strip()
    bvid, aid = extract_bilibili_id(value)
    if not bvid and not aid:
        raise ValueError("请输入有效的 Bilibili BV 号。")
    return f"https://www.bilibili.com/video/{bvid or f'av{aid}'}"


def _bilibili_api_json(url: str) -> Dict[str, Any]:
    """请求 B 站 JSON 接口。

    必须走 bili 的 curl_cffi 会话：标准库 urllib 的 TLS 指纹会被 B 站风控判为脚本，
    直接返回 `HTTP 412 Precondition Failed`（海外 IP 尤其明显），
    补齐 Cookie 与整套浏览器头也无效——实测换浏览器指纹立刻 200。
    """
    return bili.get_json(url, cookie=bili.read_cookie(), timeout=20)


def probe_bilibili_metadata(url: str) -> Tuple[VideoMetadata, Optional[float]]:
    """Fetch title, uploader and duration for a Bilibili video URL."""
    bvid, aid = extract_bilibili_id(url)
    if not bvid and not aid:
        raise ValueError("无法在此 Bilibili 链接中找到视频 ID。")

    params = {"bvid": bvid} if bvid else {"aid": aid}
    api_url = "https://api.bilibili.com/x/web-interface/view?" + urllib.parse.urlencode(params)
    data = _bilibili_api_json(api_url)

    if data.get("code") != 0:
        message = data.get("message") or f"code {data.get('code')}"
        raise RuntimeError(f"Bilibili API 错误：{message}")

    info = data.get("data") or {}
    owner = info.get("owner") or {}
    duration = info.get("duration")
    duration_float = float(duration) if duration is not None else None

    canonical = f"https://www.bilibili.com/video/{bvid or f'av{aid}'}"
    metadata = build_video_metadata(
        raw_title=info.get("title"),
        channel=owner.get("name"),
        source_url=canonical,
    )
    return metadata, duration_float


def find_video_file(directory: Path) -> Optional[Path]:
    """Return the newest non-empty video file inside a directory, if any."""
    directory = Path(directory)
    candidates = []
    for ext in VIDEO_FILE_EXTENSIONS:
        candidates.extend(directory.glob(f"*{ext}"))
    candidates = [p for p in candidates if p.is_file() and p.stat().st_size > 0]
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def find_audio_file(directory: Path) -> Optional[Path]:
    """取缓存目录里那条音轨（导入 B 站视频时下下来的 `audio.m4a`），没有就 None。

    只认 `audio.<音频扩展名>` 这个名字，**不会**误捡 `video.m4s` / `<bvid>.mp4`
    （那些是 VIDEO_FILE_EXTENSIONS，归 `find_video_file` 管）。
    """
    directory = Path(directory)
    for ext in AUDIO_FILE_EXTENSIONS:
        candidate = directory / f"{AUDIO_FILE_STEM}{ext}"
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
    return None


def download_bilibili_video(
    url: str,
    output_dir: Path,
    quality: Optional[int] = None,
    with_audio: bool = False,
) -> Path:
    """下载 B 站视频。所有平台统一走 bili 模块（纯 Python 实现）。

    bili 模块需要已登录的 cookie 才能拿更高清晰度；未登录时按接口默认清晰度。
    `with_audio=True` 时顺带下一条 DASH 音频轨到 `output_dir/audio.m4a`
    （导出 psz 要把它放进包里当伴奏；下不到就只是没有音频，不影响视频）。
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cookie = bili.read_cookie()
    return bili.download_bilibili_video_native(
        url, output_dir, quality=quality, cookie=cookie, with_audio=with_audio
    )


def is_mostly_dark_or_blank(image: Image.Image, std_threshold: float = 8.0) -> bool:
    """
    Filtra imágenes casi vacías o muy uniformes.
    """
    gray = ImageOps.grayscale(image)
    stat = ImageStat.Stat(gray)
    stddev = stat.stddev[0]
    return stddev < std_threshold


def create_blue_green_mask(
    image: Image.Image,
    target_rgb: Tuple[int, int, int] = (204, 216, 240),  # #ccd8f0
    target_tolerance: int = 48,
) -> np.ndarray:
    """
    Crea una máscara de píxeles que probablemente pertenezcan a la barra:
    - el color exacto aproximado #ccd8f0
    - tonos azules/celestes
    - tonos verdes

    Devuelve una máscara uint8 con valores 0 o 255.
    """
    rgb = np.array(image.convert("RGB"), dtype=np.uint8)

    # 1) Detección por cercanía al color #ccd8f0
    rgb_i32 = rgb.astype(np.int32)
    target = np.array(target_rgb, dtype=np.int32)

    diff = rgb_i32 - target
    dist_sq = np.sum(diff * diff, axis=2)
    target_mask = (dist_sq <= target_tolerance * target_tolerance).astype(np.uint8) * 255

    # 2) Detección general por HSV: azul/celeste/verde
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    # OpenCV HSV:
    # H va de 0 a 179.
    # Estos rangos son deliberadamente amplios porque la compresión de video cambia los tonos.
    blue_lower = np.array([80, 20, 50])
    blue_upper = np.array([145, 255, 255])
    blue_mask = cv2.inRange(hsv, blue_lower, blue_upper)

    green_lower = np.array([35, 20, 40])
    green_upper = np.array([90, 255, 255])
    green_mask = cv2.inRange(hsv, green_lower, green_upper)

    mask = cv2.bitwise_or(target_mask, blue_mask)
    mask = cv2.bitwise_or(mask, green_mask)

    return mask


def detect_vertical_playhead_band(
    color_mask: np.ndarray,
    min_band_pixels: int = 20,
    smooth_width: int = 31,
) -> Optional[Tuple[int, float]]:
    """
    Detecta la columna x donde probablemente está la franja vertical.

    En vez de borrar todos los píxeles azules/verdes sin pensar,
    miramos en qué columna se concentra más ese color.
    """
    if color_mask.ndim != 2:
        raise ValueError("color_mask 必须是灰度图像。")

    h, w = color_mask.shape

    # Cantidad de píxeles detectados por columna
    col_scores = np.sum(color_mask > 0, axis=0).astype(np.float32)

    if smooth_width < 3:
        smooth_width = 3

    if smooth_width % 2 == 0:
        smooth_width += 1

    smooth_width = min(smooth_width, max(3, w // 2))

    kernel = np.ones(smooth_width, dtype=np.float32) / smooth_width
    smoothed = np.convolve(col_scores, kernel, mode="same")

    center_x = int(np.argmax(smoothed))
    peak_score = float(smoothed[center_x])

    if peak_score < min_band_pixels:
        return None

    return center_x, peak_score


def remove_playhead_for_comparison(
    image: Image.Image,
    band_half_width: int = 60,
    min_band_pixels: int = 20,
    target_tolerance: int = 48,
    remove_color_pixels_too: bool = True,
) -> Tuple[Image.Image, Optional[int], float]:
    """
    Devuelve una versión de la imagen con la franja vertical ignorada.

    Estrategia:
    1. Detecta píxeles azules/verdes/#ccd8f0.
    2. Busca la columna donde más se concentran.
    3. Borra una franja vertical completa alrededor.
    4. Como fallback, también puede borrar píxeles azules/verdes sueltos.

    Esto se usa para comparar duplicados, no necesariamente para guardar el PDF.
    """
    rgb = np.array(image.convert("RGB"), dtype=np.uint8)

    color_mask = create_blue_green_mask(
        image,
        target_rgb=(204, 216, 240),
        target_tolerance=target_tolerance,
    )

    # Suavizamos un poco la máscara para unir bordes de la barra/playhead
    small_kernel = np.ones((3, 3), np.uint8)
    color_mask = cv2.dilate(color_mask, small_kernel, iterations=1)

    detected = detect_vertical_playhead_band(
        color_mask,
        min_band_pixels=min_band_pixels,
        smooth_width=31,
    )

    h, w, _ = rgb.shape
    removal_mask = np.zeros((h, w), dtype=np.uint8)

    band_center = None
    peak_score = 0.0

    if detected is not None:
        band_center, peak_score = detected

        x1 = max(0, band_center - band_half_width)
        x2 = min(w, band_center + band_half_width)

        # Borramos toda la franja vertical alrededor del playhead.
        removal_mask[:, x1:x2] = 255

    if remove_color_pixels_too:
        # Fallback: también borramos restos azules/verdes fuera de la franja.
        # Útil cuando las notas que están sonando cambian de color.
        color_cleanup_kernel = np.ones((5, 5), np.uint8)
        expanded_color_mask = cv2.dilate(color_mask, color_cleanup_kernel, iterations=1)
        removal_mask = cv2.bitwise_or(removal_mask, expanded_color_mask)

    cleaned = rgb.copy()
    cleaned[removal_mask > 0] = [255, 255, 255]

    return Image.fromarray(cleaned), band_center, peak_score


@dataclass
class ComparisonFrame:
    original: Image.Image
    normalized: Image.Image
    band_center: Optional[int]
    peak_score: float
    time_sec: float


def normalize_tab_for_hash(image: Image.Image) -> Image.Image:
    """
    Normaliza la imagen para comparación:
    - escala de grises
    - binarización suave

    Esto reduce diferencias menores por compresión del video.
    """
    gray = ImageOps.grayscale(image)
    arr = np.array(gray)

    # Threshold: fondo claro queda blanco, líneas/texto quedan negro.
    arr = np.where(arr < 185, 0, 255).astype(np.uint8)

    return Image.fromarray(arr)


def binarize_luminance(
    image: Image.Image,
    threshold: Optional[int] = None,
    dark_note: bool = True,
    foreground_rgb: Tuple[int, int, int] = (24, 24, 24),
    background_rgb: Tuple[int, int, int] = (255, 255, 255),
) -> Image.Image:
    """
    按亮度阈值把图像压成两种颜色：谱面（线条/音符）→ foreground_rgb、背景 → background_rgb。

    dark_note=True 表示谱面是深色（比背景暗）；False 表示谱面是浅色（比背景亮）。
    threshold=None 时用 Otsu 自动计算；若 Otsu 退化（背景/线条占比极端悬殊），
    回退到固定阈值 185（与 normalize_tab_for_hash 一致）。
    """
    gray = np.array(ImageOps.grayscale(image), dtype=np.uint8)
    if threshold is None:
        otsu, _ = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        threshold = 185 if otsu <= 5 or otsu >= 250 else int(otsu)

    mask = gray < threshold if dark_note else gray >= threshold  # True = 谱面
    out = np.where(mask[..., None], foreground_rgb, background_rgb).astype(np.uint8)
    return Image.fromarray(out)


def extract_note_mask(
    image: Image.Image,
    note_rgb: Tuple[int, int, int],
    tolerance: float = 300.0,
    softness: float = 90.0,
) -> Image.Image:
    """按音符颜色把图像转成「音符黑、其它白」的灰度图（平滑过渡）。

    逐像素计算与 note_rgb 的 RGB 欧氏距离，再用 smoothstep 在容差附近做平滑
    过渡：距离小于 (tolerance - softness) 判为音符(黑 0)，大于
    (tolerance + softness) 判为背景(白 255)，中间平滑过渡，避免锯齿硬边。
    """
    rgb = np.array(image.convert("RGB"), dtype=np.float32)
    note = np.asarray(note_rgb, dtype=np.float32)
    dist = np.sqrt(np.sum((rgb - note) ** 2, axis=-1))

    softness = max(1.0, float(softness))
    edge0 = float(tolerance) - softness
    edge1 = float(tolerance) + softness
    t = np.clip((dist - edge0) / (edge1 - edge0), 0.0, 1.0)
    smooth = t * t * (3.0 - 2.0 * t)  # smoothstep：0=音符，1=背景
    gray = (smooth * 255.0).astype(np.uint8)
    return Image.fromarray(gray, mode="L")


def recolor_gray(
    gray: Image.Image,
    text_rgb: Tuple[int, int, int],
    bg_rgb: Tuple[int, int, int],
) -> Image.Image:
    """把「音符黑、背景白」的灰度图染成 text_rgb / bg_rgb，边缘平滑过渡。"""
    g = np.array(gray.convert("L"), dtype=np.float32) / 255.0  # 0=音符，1=背景
    text = np.asarray(text_rgb, dtype=np.float32)
    bg = np.asarray(bg_rgb, dtype=np.float32)
    out = text[None, None, :] * (1.0 - g[..., None]) + bg[None, None, :] * g[..., None]
    return Image.fromarray(np.clip(out, 0.0, 255.0).astype(np.uint8))


def preprocess_for_detection(
    image: Image.Image,
    note_rgb: Optional[Tuple[int, int, int]] = None,
    tolerance: float = 300.0,
    softness: float = 90.0,
) -> Image.Image:
    """自动检测前的预处理。

    指定 note_rgb 时按音符颜色二值化（音符黑、其它白，去掉彩色背景与高亮）；
    否则回退到 neutralize_highlight（只中和彩色高亮）。
    """
    if note_rgb is not None:
        return extract_note_mask(image, note_rgb, tolerance, softness).convert("RGB")
    return neutralize_highlight(image)


def detect_playhead_in_image(
    image: Image.Image,
    min_band_pixels: int = 20,
    target_tolerance: int = 48,
) -> Tuple[Optional[int], float]:
    """
    Detecta la columna central del playhead sin borrar píxeles de color sueltos.
    """
    color_mask = create_blue_green_mask(
        image,
        target_rgb=(204, 216, 240),
        target_tolerance=target_tolerance,
    )

    small_kernel = np.ones((3, 3), np.uint8)
    color_mask = cv2.dilate(color_mask, small_kernel, iterations=1)

    detected = detect_vertical_playhead_band(
        color_mask,
        min_band_pixels=min_band_pixels,
        smooth_width=31,
    )

    if detected is None:
        return None, 0.0

    return detected


def build_playhead_mask(
    shape: Tuple[int, int],
    centers: List[Optional[int]],
    band_half_width: int,
) -> np.ndarray:
    """
    Construye una máscara única para ignorar las bandas de ambos frames.
    """
    h, w = shape
    mask = np.zeros((h, w), dtype=bool)

    for center in centers:
        if center is None:
            continue

        x1 = max(0, center - band_half_width)
        x2 = min(w, center + band_half_width)
        mask[:, x1:x2] = True

    return mask


def apply_ignore_mask(image: Image.Image, mask: np.ndarray) -> Image.Image:
    arr = np.array(image.convert("L"), dtype=np.uint8)
    arr[mask] = 255
    return Image.fromarray(arr)


def prepare_comparison_frame(
    original_img: Image.Image,
    time_sec: float,
    min_band_pixels: int,
    target_tolerance: int,
) -> ComparisonFrame:
    band_center, peak_score = detect_playhead_in_image(
        original_img,
        min_band_pixels=min_band_pixels,
        target_tolerance=target_tolerance,
    )
    normalized = normalize_tab_for_hash(original_img)

    return ComparisonFrame(
        original=original_img,
        normalized=normalized,
        band_center=band_center,
        peak_score=peak_score,
        time_sec=time_sec,
    )


def masked_diff_ratio(
    previous: ComparisonFrame,
    current: ComparisonFrame,
    band_half_width: int,
) -> Tuple[float, np.ndarray, Image.Image, Image.Image, Image.Image]:
    """
    Compara dos frames usando la misma máscara de playhead para ambos.
    """
    prev_arr = np.array(previous.normalized.convert("L"), dtype=np.uint8)
    curr_arr = np.array(current.normalized.convert("L"), dtype=np.uint8)

    if prev_arr.shape != curr_arr.shape:
        raise ValueError("比较图像必须尺寸相同。")

    ignore_mask = build_playhead_mask(
        prev_arr.shape,
        [previous.band_center, current.band_center],
        band_half_width=band_half_width,
    )
    compare_mask = ~ignore_mask

    if not np.any(compare_mask):
        return 1.0, ignore_mask, previous.normalized, current.normalized, current.normalized

    changed = (prev_arr != curr_arr) & compare_mask
    diff_ratio = float(np.count_nonzero(changed) / np.count_nonzero(compare_mask))

    prev_masked = prev_arr.copy()
    curr_masked = curr_arr.copy()
    prev_masked[ignore_mask] = 255
    curr_masked[ignore_mask] = 255

    diff_vis = np.full(curr_arr.shape, 255, dtype=np.uint8)
    diff_vis[changed] = 0

    return (
        diff_ratio,
        ignore_mask,
        Image.fromarray(prev_masked),
        Image.fromarray(curr_masked),
        Image.fromarray(diff_vis),
    )


def save_debug_images(
    comparison_dir: Path,
    index: int,
    current: ComparisonFrame,
    decision: str,
    masked_current: Optional[Image.Image] = None,
    diff_image: Optional[Image.Image] = None,
):
    safe_decision = decision.replace(" ", "_")
    prefix = f"{index:04d}_t{int(current.time_sec):05d}_{safe_decision}"

    current.normalized.convert("RGB").save(comparison_dir / f"{prefix}_normalized.png")

    if masked_current is not None:
        masked_current.convert("RGB").save(comparison_dir / f"{prefix}_masked.png")

    if diff_image is not None:
        diff_image.convert("RGB").save(comparison_dir / f"{prefix}_diff.png")


def mask_playhead_in_original(
    image: Image.Image,
    band_center: Optional[int],
    band_half_width: int,
) -> Image.Image:
    arr = np.array(image.convert("RGB"), dtype=np.uint8)
    h, w, _ = arr.shape
    mask = build_playhead_mask((h, w), [band_center], band_half_width)
    arr[mask] = [255, 255, 255]
    return Image.fromarray(arr)


def validate_crop_ratios(crop_y_start_ratio: float, crop_y_end_ratio: float) -> None:
    if not 0.0 <= crop_y_start_ratio < crop_y_end_ratio <= 1.0:
        raise ValueError(
            "裁剪范围必须满足 0 <= crop_y_start < crop_y_end <= 1。"
        )
    if crop_y_end_ratio - crop_y_start_ratio < 0.05:
        raise ValueError("垂直裁剪至少需要覆盖视频的 5%。")


def validate_crop_x_ratios(crop_x_start_ratio: float, crop_x_end_ratio: float) -> None:
    if not 0.0 <= crop_x_start_ratio < crop_x_end_ratio <= 1.0:
        raise ValueError(
            "裁剪范围必须满足 0 <= crop_x_start < crop_x_end <= 1。"
        )
    if crop_x_end_ratio - crop_x_start_ratio < 0.01:
        raise ValueError("水平裁剪至少需要覆盖视频的 1%。")


def crop_frame_rgb(
    frame_rgb: np.ndarray,
    crop_y_start_ratio: float,
    crop_y_end_ratio: float,
    crop_x_start_ratio: float = 0.0,
    crop_x_end_ratio: float = 1.0,
) -> np.ndarray:
    validate_crop_ratios(crop_y_start_ratio, crop_y_end_ratio)
    validate_crop_x_ratios(crop_x_start_ratio, crop_x_end_ratio)
    h, w, _ = frame_rgb.shape
    y1 = int(round(h * crop_y_start_ratio))
    y2 = int(round(h * crop_y_end_ratio))
    y1 = max(0, min(h - 1, y1))
    y2 = max(y1 + 1, min(h, y2))
    x1 = int(round(w * crop_x_start_ratio))
    x2 = int(round(w * crop_x_end_ratio))
    x1 = max(0, min(w - 1, x1))
    x2 = max(x1 + 1, min(w, x2))
    return frame_rgb[y1:y2, x1:x2, :]


def save_video_frame(
    video_path: Path,
    output_path: Path,
    time_sec: float = 0.0,
    max_width: int = 1280,
) -> Path:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频：{video_path}")

    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, time_sec) * 1000)
    ok, frame = cap.read()
    cap.release()

    if not ok:
        raise RuntimeError(f"无法在 t={time_sec:.2f}s 读取帧")

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(frame_rgb)

    if image.width > max_width:
        ratio = max_width / image.width
        image = image.resize((max_width, int(image.height * ratio)), RESAMPLE)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(output_path, quality=90)
    return output_path


def get_video_duration(video_path: Path) -> float:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频：{video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return frame_count / fps if fps > 0 else 0.0


class _SequentialReader:
    """按时间顺序取帧，避免每帧都 seek。

    实测 1080p 每次 `CAP_PROP_POS_MSEC` 定位 ≈3.3 秒（要重解关键帧）：
    一首 4 分钟的歌按 1 秒采样 = 233 次 seek ≈ 13 分钟。改成顺序 `grab()`
    跳过中间帧之后，整片解一遍约 40 秒，结果完全一样。
    """

    def __init__(self, cap: "cv2.VideoCapture", fps: float) -> None:
        self.cap = cap
        self.fps = float(fps) if fps and fps > 1 else 25.0
        self.pos = 0                      # 下一个要 grab 的帧号

    def read_at(self, t: float):
        target = int(round(max(0.0, t) * self.fps))
        if target < self.pos - 2:         # 往回跳：只能 seek
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, target)
            self.pos = target
            return self.cap.read()
        while self.pos <= target:
            if not self.cap.grab():
                return False, None
            self.pos += 1
        return self.cap.retrieve()


def extract_unique_crops(
    video_path: Path,
    crops_dir: Path,
    comparison_dir: Optional[Path] = None,
    sample_every_sec: float = 2.0,
    crop_top_ratio: Optional[float] = 1.0,
    crop_y_start_ratio: Optional[float] = None,
    crop_y_end_ratio: Optional[float] = None,
    crop_x_start_ratio: float = 0.0,
    crop_x_end_ratio: float = 1.0,
    hash_threshold: int = 16,
    hash_size: int = 12,
    diff_threshold: float = 0.010,
    compare_window: int = 1,
    debug_diffs: bool = False,
    start_sec: float = 0.0,
    end_sec: Optional[float] = None,
    save_cleaned: bool = False,
    band_half_width: int = 90,
    min_band_pixels: int = 20,
    target_tolerance: int = 48,
    progress_callback: Optional[ProgressCallback] = None,
    allow_dedup_fallback: bool = True,
    _depth: int = 0,
) -> ExtractionStats:
    """
    Extrae capturas cada X segundos, recorta la parte superior,
    elimina duplicados ignorando la franja vertical azul/verde móvil,
    y guarda las imágenes finales.
    """
    if crop_y_start_ratio is None:
        crop_y_start_ratio = 0.0
    if crop_y_end_ratio is None:
        crop_y_end_ratio = crop_top_ratio if crop_top_ratio is not None else 1.0
    validate_crop_ratios(crop_y_start_ratio, crop_y_end_ratio)
    validate_crop_x_ratios(crop_x_start_ratio, crop_x_end_ratio)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频：{video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = frame_count / fps if fps > 0 else 0

    if end_sec is None or end_sec > duration:
        end_sec = duration

    crops_dir.mkdir(parents=True, exist_ok=True)

    if comparison_dir is not None:
        comparison_dir.mkdir(parents=True, exist_ok=True)

    current_time = start_sec
    stats = ExtractionStats(
        duration=duration,
        start_sec=start_sec,
        end_sec=end_sec,
    )
    recent_kept: List[ComparisonFrame] = []
    saved_times: Dict[str, float] = {}
    compare_window = max(1, compare_window)

    print(f"检测到时长：{duration:.2f}s")
    print(f"处理范围：{start_sec:.2f}s 到 {end_sec:.2f}s")
    print(f"每隔 {sample_every_sec:.2f}s 截图")
    print(
        f"diff_threshold={diff_threshold:.4f}, "
        f"compare_window={compare_window}, band_half_width={band_half_width}"
    )
    print(
        f"crop_y_start={crop_y_start_ratio:.3f}, "
        f"crop_y_end={crop_y_end_ratio:.3f}"
    )
    if progress_callback is not None:
        progress_callback("started", stats)

    reader = _SequentialReader(cap, fps)
    while current_time <= end_sec:
        # 顺序取帧（不是 seek）：同样的采样点，快一个数量级，画面完全一致
        ok, frame = reader.read_at(current_time)
        if not ok:
            break

        stats.frames_checked += 1

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        cropped = crop_frame_rgb(
            frame_rgb,
            crop_y_start_ratio,
            crop_y_end_ratio,
            crop_x_start_ratio,
            crop_x_end_ratio,
        )

        original_img = Image.fromarray(cropped)

        if is_mostly_dark_or_blank(original_img):
            current_time += sample_every_sec
            continue

        current_comparison = prepare_comparison_frame(
            original_img,
            time_sec=current_time,
            min_band_pixels=min_band_pixels,
            target_tolerance=target_tolerance,
        )

        best_diff = None
        best_masked_current = None
        best_diff_image = None
        is_duplicate = False

        for previous_comparison in recent_kept[-compare_window:]:
            (
                diff_ratio,
                _ignore_mask,
                _masked_previous,
                masked_current,
                diff_image,
            ) = masked_diff_ratio(
                previous_comparison,
                current_comparison,
                band_half_width=band_half_width,
            )

            if best_diff is None or diff_ratio < best_diff:
                best_diff = diff_ratio
                best_masked_current = masked_current
                best_diff_image = diff_image

            if diff_ratio <= diff_threshold:
                is_duplicate = True
                break

        if is_duplicate:
            stats.duplicates_skipped += 1
            if comparison_dir is not None and debug_diffs:
                save_debug_images(
                    comparison_dir,
                    stats.frames_checked,
                    current_comparison,
                    decision=f"duplicate_diff_{best_diff:.4f}",
                    masked_current=best_masked_current,
                    diff_image=best_diff_image,
                )
            if progress_callback is not None:
                progress_callback("frame", stats)
            current_time += sample_every_sec
            continue

        output_path = crops_dir / (
            f"crop_{stats.captures_kept:04d}_t{int(current_time):05d}.png"
        )

        if save_cleaned:
            save_image = mask_playhead_in_original(
                original_img,
                current_comparison.band_center,
                band_half_width=band_half_width,
            )
        else:
            save_image = original_img

        save_image.convert("RGB").save(output_path)
        saved_times[output_path.name] = float(current_time)

        if comparison_dir is not None:
            save_debug_images(
                comparison_dir,
                stats.frames_checked,
                current_comparison,
                decision=(
                    f"kept_diff_{best_diff:.4f}"
                    if best_diff is not None
                    else "kept_first"
                ),
                masked_current=best_masked_current,
                diff_image=best_diff_image if debug_diffs else None,
            )

        stats.captures_kept += 1
        recent_kept.append(current_comparison)

        band_info = "sin banda detectada"
        if current_comparison.band_center is not None:
            band_info = (
                f"band x={current_comparison.band_center}, "
                f"peak={current_comparison.peak_score:.1f}"
            )

        diff_info = "diff=初始"
        if best_diff is not None:
            diff_info = f"diff={best_diff:.4f}"

        print(
            f"[{stats.captures_kept:03d}] 已保存 t={current_time:.2f}s | "
            f"{diff_info} | {band_info}"
        )
        if progress_callback is not None:
            progress_callback("frame", stats)

        current_time += sample_every_sec

    cap.release()

    print(f"已检查帧数：{stats.frames_checked}")
    print(f"跳过重复：{stats.duplicates_skipped}")
    print(f"最终截图：{stats.captures_kept}")
    if progress_callback is not None:
        progress_callback("finished", stats)

    times_path = crops_dir / "times.json"
    try:
        with times_path.open("w", encoding="utf-8") as fh:
            json.dump(saved_times, fh, ensure_ascii=False)
    except OSError:
        pass

    # 去重兜底：检查了 ≥10 帧却只留了 ≤2 张，几乎肯定是差异阈值过高——
    # 稀疏滚动谱条（底部细线 TAB）每步只挪动一点，真正变化的像素不到 1%，
    # 被当成“重复帧”整批删掉。此时自动用更敏感阈值重跑，并把“自动放宽”如实
    # 回报（dedup_fallback），让用户知道这结果不是原阈值给的、仍有机会手动调。
    # 仅在用户确实开了去重（原阈值>0）时才触发；显式要“保留全部帧”(阈值=0)不触发。
    #
    # **静止谱面不许兜底**：这类视频 90% 的相邻帧本来就一模一样，只留 1~2 张是
    # 正确结果。兜底会把阈值砸到 0.0008~0.0009，于是同一页谱被拆成 8 张差 0.1%
    # 的图（实测 38 号：8 张里 6 组近重复）。所以由调用方按版式传 allow=False。
    if (allow_dedup_fallback
            and stats.captures_kept <= 2 and stats.frames_checked >= 10
            and diff_threshold > 0 and _depth < 2):
        lo = max(0.0008, diff_threshold * 0.15)
        # 清空上一轮截图，避免两轮产物叠加
        for old in crops_dir.glob("*.png"):
            old.unlink(missing_ok=True)
        (crops_dir / "times.json").unlink(missing_ok=True)
        print(f"[去重兜底] 原阈值 {diff_threshold:.4f} 只留 {stats.captures_kept} 张，"
              f"自动降到 {lo:.4f} 重跑")
        retry = extract_unique_crops(
            video_path, crops_dir, comparison_dir=comparison_dir,
            sample_every_sec=sample_every_sec,
            crop_y_start_ratio=crop_y_start_ratio, crop_y_end_ratio=crop_y_end_ratio,
            crop_x_start_ratio=crop_x_start_ratio, crop_x_end_ratio=crop_x_end_ratio,
            hash_threshold=hash_threshold, hash_size=hash_size,
            diff_threshold=lo, compare_window=compare_window,
            debug_diffs=debug_diffs, start_sec=start_sec, end_sec=end_sec,
            save_cleaned=save_cleaned, band_half_width=band_half_width,
            min_band_pixels=min_band_pixels, target_tolerance=target_tolerance,
            progress_callback=progress_callback, allow_dedup_fallback=False,
            _depth=_depth + 1,
        )
        if retry.captures_kept > stats.captures_kept:
            retry.dedup_fallback = True
            retry.dedup_fallback_threshold = lo
            return retry

    return stats


# 中文（CJK）标题/作者必须能找到一款带中文字形的字体，否则 PIL 会退化为
# 默认 bitmap 字体而把所有汉字/假名渲染成“豆腐块”。因此这里同时收录
# Windows 与 macOS 系统自带的字体文件：
#   - Windows: 微软雅黑 msyh.ttc / 黑体 simhei.ttf / 宋体 simsun.ttc 等
#   - macOS:   PingFang 不存在于固定路径,改用 苹方同款字形稳定的
#              Hiragino Sans GB.ttc、宋体 Songti.ttc、STHeiti（黑体）
#   - 通用:    DejaVu Sans（不带中文,仅兜底西文/页码）
_FONT_FILES = {
    "msyh": ["msyh.ttc", "msyh.ttf"],
    "hiragino": [
        "Hiragino Sans GB.ttc",
        "Hiragino Kaku Gothic ProN.ttc",
    ],
    "songti": ["Songti.ttc"],
    "heiti": ["STHeiti Light.ttc", "STHeiti Medium.ttc"],
    "simsun": ["simsun.ttc", "simsun.ttf"],
    "simhei": ["simhei.ttf"],
    "simkai": ["simkai.ttf"],
    "arial": ["arial.ttf"],
    "segoe": ["segoeui.ttf"],
    "calibri": ["calibri.ttf"],
    "verdana": ["verdana.ttf"],
}

# 兜底候选：优先 CJK 字体（macOS 先 Hiragino 再 Songti/STHeiti,Windows 走
# 微软雅黑/宋体/黑体）,保证中文标题/作者正常渲染；最后的无中文字体仅兜底西文。
_DEFAULT_FONT_FILES = [
    "Hiragino Sans GB.ttc",
    "Songti.ttc",
    "STHeiti Light.ttc",
    "msyh.ttc",
    "msyh.ttf",
    "simhei.ttf",
    "simsun.ttc",
    "arial.ttf",
    "segoeui.ttf",
    "calibri.ttf",
    "verdana.ttf",
    "DejaVuSans.ttf",
]


def load_font(size: int, family: Optional[str] = None):
    # 跨平台候选目录（macOS 中文字体多位于 System/Library/Fonts 及其
    # Supplemental 子目录；Windows 位于 Fonts；Linux 常见于 /usr/share/fonts）。
    candidate_dirs = [
        Path("/System/Library/Fonts"),
        Path("/System/Library/Fonts/Supplemental"),
        Path("/Library/Fonts"),
        Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts",
        Path("/usr/share/fonts/opentype"),
        Path("/usr/share/fonts/truetype"),
        Path.home() / "Library" / "Fonts",
        Path("."),
    ]
    # 若指定了字体族,优先其专属文件；随后无论如何都按兜底顺序（含各平台
    # 中文字体）继续找,保证中文能命中一款可用的 CJK 字体。
    names = list(_FONT_FILES.get(family or "", [])) + _DEFAULT_FONT_FILES

    for name in names:
        for font_path in (Path(d) / name for d in candidate_dirs):
            try:
                if font_path.is_file():
                    return ImageFont.truetype(str(font_path), size)
            except OSError:
                continue

    return ImageFont.load_default()


def hex_to_rgb(value: str, default: Tuple[int, int, int] = (24, 24, 24)) -> Tuple[int, int, int]:
    value = (value or "").strip().lstrip("#")
    if len(value) == 6:
        try:
            return (int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16))
        except ValueError:
            pass
    return default


def text_size(draw: ImageDraw.ImageDraw, text: str, font) -> Tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def header_line_height(font) -> int:
    """标题/作者行高 = 字号 × 固定比例，与前端 CSS line-height 保持一致。"""
    return max(1, int(round(font.size * HEADER_LINE_HEIGHT_RATIO)))


def wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font,
    max_width: int,
) -> List[str]:
    # 按字符换行（中英文混排时逐字累加，超宽即断行），与前端 overflow-wrap:anywhere 一致。
    if not text:
        return []
    lines = []
    current = ""
    for ch in text:
        candidate = current + ch
        candidate_w, _ = text_size(draw, candidate, font)
        if current and candidate_w > max_width:
            lines.append(current.rstrip())
            current = ch.lstrip()
        else:
            current = candidate
    if current.strip():
        lines.append(current.rstrip())
    return lines


def draw_first_page_header(
    page: Image.Image,
    title_lines: Optional[List[str]],
    source_url: Optional[str],
    page_width: int,
    page_height: int,
    margin: int,
    text_color: str = "181818",
    title_spacing: Optional[int] = None,
) -> int:
    """在第一页顶部绘制多行标题，返回图片列表的起始 Y 坐标。

    title_lines[0] 按标题字号，其余行按作者字号；source_url 以小字右对齐。
    标题部分由 (title_spacing + 文字 + title_spacing) 组成，而非固定高度占比。
    """
    lines = [ln.strip() for ln in (title_lines or []) if ln.strip()]
    url = (source_url or "").strip()
    if not lines and not url:
        return margin

    title_size = max(16, int(HEADER_TITLE_SIZE))
    draw = ImageDraw.Draw(page)
    title_font = load_font(title_size, HEADER_FONT_FAMILY)
    author_font = load_font(max(14, int(round(title_size * 0.4375))), HEADER_FONT_FAMILY)
    source_font = load_font(max(12, int(round(title_size * 0.25))), HEADER_FONT_FAMILY)
    color = hex_to_rgb(text_color)
    max_text_width = page_width - 2 * margin

    spacing = title_spacing if title_spacing is not None else int(page_height * HEADER_HEIGHT_RATIO)

    # 逐行：第一行标题字号，其余作者字号；超宽自动换行。
    entries = []  # (text, font)
    for i, raw in enumerate(lines):
        font = title_font if i == 0 else author_font
        for wl in wrap_text(draw, raw, font, max_text_width) or [raw]:
            entries.append((wl, font))
    url_entries = [
        (wl, source_font)
        for wl in (wrap_text(draw, url, source_font, max_text_width)[:2] if url else [])
    ]

    # 文字块总高：标题/作者行间 8px，链接块前 12px、行间 4px。
    text_h = 0
    for idx, (txt, font) in enumerate(entries):
        text_h += header_line_height(font)
        if idx < len(entries) - 1:
            text_h += 8
    if url_entries:
        text_h += 12
        for idx, (txt, font) in enumerate(url_entries):
            text_h += header_line_height(font)
            if idx < len(url_entries) - 1:
                text_h += 4

    header_height = spacing + text_h + spacing
    y = margin + spacing

    for txt, font in entries:
        w_, _ = text_size(draw, txt, font)
        draw.text(((page_width - w_) / 2, y), txt, fill=color, font=font)
        y += header_line_height(font) + 8

    if url_entries:
        y += 4
        for txt, font in url_entries:
            w_, _ = text_size(draw, txt, font)
            draw.text((page_width - margin - w_, y), txt, fill=color, font=font)
            y += header_line_height(font) + 4

    return header_height


def crop_image_horizontal(img: Image.Image, left: float, right: float) -> Image.Image:
    w, h = img.size
    x0 = int(round(w * left))
    x1 = int(round(w * right))
    return img.crop((x0, 0, x1, h))


def crop_image_horizontal_centered(
    img: Image.Image, left: float, right: float, bg_color: str = "white"
) -> Image.Image:
    """水平裁剪后保持原图尺寸，居中显示，两侧用背景色填充。

    与 crop_image_horizontal 直接裁成窄图不同，这里把保留区域贴到一张
    与原图等宽的画布上居中，这样在 PDF 里不会被横向拉伸放大。
    """
    w, h = img.size
    x0 = max(0, min(w, int(round(w * left))))
    x1 = max(x0, min(w, int(round(w * right))))
    if x0 <= 0 and x1 >= w:
        return img

    cropped = img.crop((x0, 0, x1, h))
    canvas = Image.new("RGB", (w, h), bg_color)
    canvas.paste(cropped, ((w - cropped.width) // 2, 0))
    return canvas


# -*- coding: utf-8 -*-
"""小节线（竖线）检测 —— 自研实现（v3.12.9）。

历史说明：这里曾经是「移植自 score_capture_ref 的 image_process.py」的一段
GPL-3.0 代码。为让整个项目能以 MIT 开源发布（v3.12.9 重写），以下实现全部
基于本项目在 v3.11~v3.12 实测标定的自研判据（见 tab_stitch.find_barlines 的
cov>0.88 / mn>110 / 组宽≤5px 三条），与旧实现的算法结构无关。

判据来源（全部是本项目实测）：
  · 小节线是**贯穿六线谱整段**的细竖线：在 TAB 段内列覆盖率高（>0.88）、
    组宽≤5px、最暗像素不是纯黑（音符数字叠摞也能凑出 0.6~0.7 覆盖率，靠
    「最暗>110」排除）；
  · 谱线行范围用「行墨迹占比」找连续横线组；
  · 小节宽度天然不均（实测 246~480px 并存），估宽用 p75 剔误检后取 p25。
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps


def _to_gray_np(image: Image.Image) -> np.ndarray:
    """统一转灰度 numpy（深底浅字自动反色成白底黑字）。"""
    gray = np.array(ImageOps.grayscale(image), dtype=np.uint8)
    if float(gray.mean()) < 128:
        gray = 255 - gray
    return gray


def _self_staff_band(gray: np.ndarray) -> Optional[Tuple[int, int]]:
    """找六线谱的行范围：谱线是接近满宽的横线，取「横线行」的极值组。

    返回 (top, bottom)；找不到横线时返回 None（调用方回退全图）。
    """
    h, w = gray.shape
    if h < 8 or w < 8:
        return None
    line_rows = np.where((gray[:, : w] < 215).sum(axis=1) > w * 0.72)[0]
    if line_rows.size < 2:
        return None
    # 谱线行里偶发的孤点（比如进度条的细横线）不影响：取最大连续组的极值。
    groups: List[Tuple[int, int]] = []
    start = prev = int(line_rows[0])
    for y in line_rows[1:]:
        if y - prev <= 6:
            prev = y
        else:
            groups.append((start, prev))
            start = prev = y
    groups.append((start, prev))
    # 六线谱一组至少 5 根线 → 组内行数≥3（谱线粗 1~3px）
    staff = [g for g in groups if g[1] - g[0] >= 3]
    if not staff:
        staff = [max(groups, key=lambda g: g[1] - g[0])]
    return max(staff, key=lambda g: g[1] - g[0])


def _self_barline_columns(gray: np.ndarray, top: int, bottom: int) -> List[int]:
    """在谱线带内找贯穿细竖线的列中心（tab_stitch 同款三判据）。"""
    band = gray[top:bottom + 1, :].astype(np.int16)
    if band.shape[0] < 6:
        return []
    cov = (band < 240).mean(axis=0)
    mn = band.min(axis=0)
    flag = (cov > 0.85) & (mn > 105)
    # 组宽度≤5px 的才算细线
    cols = np.where(flag)[0]
    if cols.size == 0:
        return []
    groups: List[Tuple[int, int]] = []
    start = prev = int(cols[0])
    for x in cols[1:]:
        if x - prev <= 2:
            prev = x
        else:
            groups.append((start, prev))
            start = prev = x
    groups.append((start, prev))
    centers = []
    last = -10
    for a, b in groups:
        if b - a + 1 > 5:
            continue
        p = (a + b) // 2
        if p - last <= 8:
            continue
        centers.append(p)
        last = p
    return centers


def _self_estimate_measure_width(gaps: List[int]) -> float:
    """估一小节的像素宽。

    小节宽度天然不均（实测同一首曲子 246/318/336/378 并存，±22%），检测还会
    同时多检（音符符干 24~182px）和漏检（相邻小节并成 510px）。做法：
    p75 当上界参照，把小于它 55% 的间距当误检剔掉，剩下取 p25——
    偏小的一侧更接近单小节（漏检造成的是大段）。
    """
    g = sorted(int(x) for x in gaps if x > 0)
    if not g:
        return 0.0
    if len(g) <= 2:
        return float(np.median(g))
    p75 = float(np.percentile(g, 75))
    clean = [x for x in g if x >= 0.55 * p75]
    if not clean:
        clean = g
    return float(np.percentile(clean, 25)) if len(clean) > 1 else float(clean[0])


# 兼容旧名（refine_barlines 等处引用）
_estimate_measure_width = _self_estimate_measure_width


def detect_measure_barlines(
    image: Image.Image,
    ink_threshold: int = 150,
    staff_row_ratio: float = 0.30,
    span_ratio: float = 0.50,
    merge_gap: int = 4,
    min_margin: int = 3,
    coefficient_horizontal: float = 0.7,
    coefficient_vertical: float = 0.8,
) -> List[int]:
    """检测谱面（tab）里的小节线（竖线），返回升序的 x 像素坐标。

    主路径：谱线带内找贯穿细竖线（自研三判据）；谱线定位失败或竖线过少时，
    回退到逐列墨迹占比启发式（保留旧参数签名以兼容调用方）。
    """
    gray = _to_gray_np(image)
    h, w = gray.shape
    band = _self_staff_band(gray)
    if band is not None:
        top, bottom = band
        # 谱线带只覆盖六线谱本身；和弦名/技巧标注在上方，纵贯判据只看谱线带
        # 才不会把「一摞相同数字」误判成小节线。
        bars = _self_barline_columns(gray, top, bottom)
        bars = [x for x in bars if min_margin <= x <= w - min_margin]
        if len(bars) >= 2:
            return sorted(bars)
    return _self_ink_ratio_barlines(
        gray,
        ink_threshold=ink_threshold,
        staff_row_ratio=staff_row_ratio,
        span_ratio=span_ratio,
        merge_gap=merge_gap,
        min_margin=min_margin,
    )


def _self_ink_ratio_barlines(
    gray: np.ndarray,
    ink_threshold: int = 150,
    staff_row_ratio: float = 0.30,
    span_ratio: float = 0.50,
    merge_gap: int = 4,
    min_margin: int = 3,
) -> List[int]:
    """回退：逐列墨迹占比（谱线带内 ≥span_ratio 的列视为竖线候选）。

    比主路径宽容：cov 判据对浅色/半透明小节线可能漏检，占比法只要求
    「这条列在谱线带里大部分是暗的」。
    """
    h, w = gray.shape
    ink = gray < ink_threshold
    row_ratio = ink.sum(axis=1).astype(np.float64) / max(1, w)
    staff_rows = np.where(row_ratio >= staff_row_ratio)[0]
    if staff_rows.size < 6:
        top, bottom = 0, h - 1
    else:
        top, bottom = int(staff_rows.min()), int(staff_rows.max())
    band_h = bottom - top + 1
    if band_h < 6:
        return []
    col_ratio = ink[top:bottom + 1, :].sum(axis=0).astype(np.float64) / band_h
    candidates = np.where(col_ratio >= span_ratio)[0]
    if candidates.size == 0:
        return []
    groups: List[List[int]] = []
    cur = [int(candidates[0])]
    for x in candidates[1:]:
        if int(x) - cur[-1] <= merge_gap:
            cur.append(int(x))
        else:
            groups.append(cur)
            cur = [int(x)]
    groups.append(cur)
    centers = [int(round(sum(g) / len(g))) for g in groups]
    return [x for x in centers if min_margin <= x <= w - min_margin]
def trim_background_edges(
    image: Image.Image,
    delta: float = 50.0,
    max_ratio: float = 0.14,
    max_side_ratio: float = 0.03,
) -> Image.Image:
    """裁掉谱条四周混进来的视频画面边缘。

    两个来源，都在实测里咬过人：

    · **上下**：自动检测给的 crop 是按「墨迹连续块」外扩的，顶部常带上十几像素
      实拍画面（深色木头/衣服/墙），导出 PDF 后每行头顶多一条深色横带。
    · **左右**：视频最右侧有 2~6px 纯黑（实测亮度 2），crop_x_end=1.0 会把它带进来。
      切条后它落在每屏最后一条的右边缘，放大 1.1~1.2 倍后就是 PDF 里那道
      **贯穿整行的黑竖杠**（实测 final_0004 右边缘亮度=2，换算位置与渲染出的
      x=353 完全吻合）。

    判据（v3.12.4 重写上下部分）：逐行均值里先估「纸色」（90 分位），再用
    「最长连续纸行段」定谱面上下界。旧版用全帧中位数当参考——当用户框选带进
    大块实拍画面时（jAki 640×360 帧：谱面只占上部 140px，实拍占 220px），
    中位数被实拍主导，白纸谱面区反而每行都「偏离中位数 > delta」被当成背景，
    从顶部裁掉 max_ratio 上限那么多的行——和弦名（E/Am）和 let ring 标注
    正好住在谱面顶端，整块被裁没（实测 15 条 final 的顶部 y=51 起才有内容，
    与弦区 y=0..50 全部丢失）。新判据下纸行（含和弦/谱线的行，均值只比纸色
    低十几）都保留，实拍行（均值远低于纸色）从两端裁掉。

    只从边缘往里收，左右最多 max_side_ratio，宁可留一点背景也不裁到音符。
    """
    gray = np.array(ImageOps.grayscale(image), dtype=np.float32)
    if gray.ndim != 2 or gray.shape[0] < 24 or gray.shape[1] < 24:
        return image

    h, w = gray.shape

    # ── 上下：以纸色为参考，取最长连续纸行段（允许谱线行的短暂下探）──
    row_mean = gray.mean(axis=1)
    paper = float(np.percentile(row_mean, 90))
    is_paper = row_mean >= paper - 30.0
    # 谱线/符干/横梁行会把行均值拉低 20~60，且不总是窄条（符干密集时整行
    # 均值 116~175）。谱面底部以「连续 ≥10 行的深色带」为界：深带往下如果
    # 一直不是纸（实拍画面），谱面就结束在这条带之前。小下探（≤6 行）不断开，
    # 深带（≤8 行）后紧跟 ≥4 行纸则并回（纸-深带-纸夹心）。
    gap = 0
    dark_run = 0
    runs: List[Tuple[int, int]] = []
    start = None
    for i in range(h):
        if is_paper[i]:
            if start is None:
                start = i
            gap = 0
            dark_run = 0
        elif start is not None:
            gap += 1
            dark_run += 1
            if gap > 6 and (dark_run > 8 or i + 1 >= h
                            or not is_paper[i + 1:i + 5].any()):
                runs.append((start, i - min(gap, dark_run) + 1))
                start = None
                gap = 0
                dark_run = 0
    if start is not None:
        runs.append((start, h))
    top, bottom = 0, h - 1
    if runs:
        a, b = max(runs, key=lambda r: r[1] - r[0])
        if b - a >= max(8, int(h * 0.4)):    # 谱面段太短说明判据不适用，放弃
            top, bottom = a, b - 1

    # ── 左右（在上下裁完的范围内量列均值）──
    band = gray[top : bottom + 1, :]
    col_mean = band.mean(axis=0)
    cmed = float(np.median(col_mean))
    slim = max(1, int(w * max_side_ratio))
    left = 0
    while left < slim and abs(float(col_mean[left]) - cmed) > delta:
        left += 1
    right = w - 1
    while (w - 1 - right) < slim and abs(float(col_mean[right]) - cmed) > delta:
        right -= 1
    if right - left < max(8, int(w * 0.5)):
        left, right = 0, w - 1

    if top == 0 and bottom == h - 1 and left == 0 and right == w - 1:
        return image
    return image.crop((left, top, right + 1, bottom + 1))


def refine_barlines(
    bars: List[int],
    width: int,
    fill_ratio: float = 1.45,
    nonuniform_ratio: float = 0.35,
    merge_ratio: float = 0.50,
    narrow_ratio: float = 0.55,
    edge_margin: int = 6,
) -> Tuple[List[int], float]:
    """把小节线检测结果收拾成「每条 ≈ 一个小节」的可靠边界。

    detect_measure_barlines 在真实视频上会有四类错（全部来自 Burning 实测）：
      1. **漏检**——视频里的播放高亮块（浅黄/浅绿底）把该处小节的竖线对比度压掉。
         实测 40s 一屏间距 322/318/246/336/**510**，510 那段其实是两个小节。
      2. **多检**——音符符干、反复记号被当成小节线，切出 125/182 这种窄段。
      3. **画面黑边**——最右侧 2~6px 是纯黑，列向墨迹占比 100%，被当成一根
         "小节线"，切出 3px 的垃圾竖条（原版 PDF 里那几条细缝就是它）。
      4. **首尾残片**——第一条线左边是谱号/拍号/速度标记，最后一条线右边是画面边缘。

    处理顺序（每一步都实测过效果）：
      · 贴边（width-edge_margin 以内）的线直接丢（黑边）；
      · 间距 > fill_ratio·m 的段按 k=round(span/m) 等分，补回漏掉的线；
      · 首/末段 < merge_ratio·m 时去掉那根线，让残片并进相邻小节（不丢音符）；
      · 中间 < narrow_ratio·m 的窄段，挑「去掉后两侧都更像一个小节」的那根线去掉。

    返回 `(bars, m)`：收拾后的升序像素坐标，以及估出来的小节像素宽。
    `bars` 不足 2 条（整屏没检出）时由调用方拿别屏的 m 兜底。
    """
    xs = sorted({int(round(b)) for b in bars if edge_margin // 2 <= b <= width - edge_margin})
    if not xs:
        return [], 0.0

    cuts = [0] + xs + [width]
    gaps = [cuts[i + 1] - cuts[i] for i in range(len(cuts) - 1)]
    # 只用内部间距定基准：首尾两段是残片，会把 m 拉小
    m = _estimate_measure_width(gaps[1:-1] if len(gaps) > 2 else gaps)
    if m <= 1:
        return xs, 0.0

    # 1) 补漏检：明显宽于一个小节的段等分
    out = list(xs)
    for a, b in zip(cuts, cuts[1:]):
        span = b - a
        if span <= fill_ratio * m:
            continue
        k = int(round(span / m))
        if k < 2:
            continue
        # 等分后每段要落在 m 附近，偏离过大说明不是「漏了一根线」（可能是换行/双栏）
        if abs(span / k - m) > nonuniform_ratio * m:
            continue
        step = span / k
        for j in range(1, k):
            x = int(round(a + step * j))
            if edge_margin // 2 <= x <= width - edge_margin:
                out.append(x)
    out = sorted(set(out))

    # 2) 首尾残片并进相邻小节（最多去掉 2 根，避免把正常小节也吃掉）
    for _ in range(2):
        if out and (width - out[-1]) < merge_ratio * m:
            out.pop()
        else:
            break
    for _ in range(2):
        if out and out[0] < merge_ratio * m:
            out.pop(0)
        else:
            break

    # 3) 中间窄段（多检）：去掉一根线，挑让左右两侧都更像一个小节的那个
    for _ in range(4):
        cuts = [0] + out + [width]
        best_score = None
        best_idx = None
        for i in range(1, len(cuts) - 1):
            left = cuts[i] - cuts[i - 1]
            right = cuts[i + 1] - cuts[i]
            if left >= narrow_ratio * m and right >= narrow_ratio * m:
                continue                      # 两侧都够宽，不是碎段
            if left + right > 1.8 * m:
                continue                      # 合并后过宽，说明本来就该分开
            score_new = abs(left + right - m)
            score_old = abs(left - m) + abs(right - m)
            if score_new >= score_old:
                continue
            if best_score is None or score_new < best_score:
                best_score, best_idx = score_new, i
        if best_idx is None:
            break
        out.pop(best_idx - 1)                 # cuts 索引 i 对应 out 索引 i-1

    return out, m


def split_into_measures(image: Image.Image, bars: List[int]) -> List[Image.Image]:
    """把一张图按小节线（含图片左右边界）切成若干竖条。"""
    w, h = image.size
    cuts = [0] + sorted(set(int(x) for x in bars if 0 <= x <= w)) + [w]
    strips: List[Image.Image] = []
    for i in range(len(cuts) - 1):
        x0, x1 = cuts[i], cuts[i + 1]
        if x1 - x0 >= 1:
            strips.append(image.crop((x0, 0, x1, h)))
    return strips


def _best_stitch_offset(a: np.ndarray, b: np.ndarray) -> float:
    """返回 a、b（灰度图）之间最佳水平重叠偏移（相对 a 宽的 0..1 比例）。

    即 a 的右 d 列与 b 的左 d 列内容重合时，MSE 最小的 d。
    """
    h = min(a.shape[0], b.shape[0])
    a = a[:h, :]
    b = b[:h, :]
    wa, wb = a.shape[1], b.shape[1]
    max_d = min(wa, wb) - 1
    if max_d < 8:
        return 0.0

    d_min = max(1, int(max_d * 0.15))
    d_max = int(max_d * 0.85)
    step = max(1, (d_max - d_min) // 160)

    best_d, best_err = 0, float("inf")
    for d in range(d_min, d_max + 1, step):
        err = float(np.mean((a[:, -d:].astype(np.float64) - b[:, :d].astype(np.float64)) ** 2))
        if err < best_err:
            best_err, best_d = err, d
    # 局部细化
    lo = max(d_min, best_d - step)
    hi = min(d_max, best_d + step)
    for d in range(lo, hi + 1):
        err = float(np.mean((a[:, -d:].astype(np.float64) - b[:, :d].astype(np.float64)) ** 2))
        if err < best_err:
            best_err, best_d = err, d
    return best_d / wa


def _to_gray_resized(img: Image.Image, max_width: int) -> Tuple[np.ndarray, float]:
    """灰度化并按最大宽度缩放，返回 (灰度数组, 缩放比例)。"""
    g = np.array(ImageOps.grayscale(img), dtype=np.uint8)
    ratio = 1.0
    if g.shape[1] > max_width:
        ratio = max_width / g.shape[1]
        g = cv2.resize(
            g,
            (max_width, max(1, int(round(g.shape[0] * ratio)))),
            interpolation=cv2.INTER_AREA,
        )
    return g, ratio


def neutralize_highlight(
    image: Image.Image,
    saturation_threshold: int = 30,
    dark_ink_v: int = 140,
    light_ink_v: int = 140,
) -> Image.Image:
    """中和「当前小节」的彩色高亮背景，保留黑白谱线。

    谱面是黑/白（可能被高亮轻微染色），高亮背景是彩色且较饱和。思路：
      1) 饱和度通道 + 现有蓝/绿目标色共同定位「彩色」像素；
      2) 按整体明暗判断谱面极性，用亮度把「谱线（墨迹）」保护起来，避免
         高亮把黑/白谱线也轻微染色后被误擦；
      3) 用非彩色、非谱线的像素估算普通背景色，把高亮背景填回背景色，
         使高亮两侧的伪竖边消失、高亮区内的谱线保留。
    """
    rgb = np.array(image.convert("RGB"), dtype=np.uint8)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    # 彩色掩码：较饱和像素 + 现有蓝/绿/目标色（覆盖较淡的蓝绿高亮）
    color_mask = (sat > saturation_threshold).astype(np.uint8) * 255
    color_mask = cv2.bitwise_or(color_mask, create_blue_green_mask(image))
    # 轻微膨胀，把高亮的柔和边缘一并覆盖
    color_mask = cv2.dilate(color_mask, np.ones((5, 5), np.uint8), iterations=1)

    # 谱线（墨迹）保护：按整体明暗决定谱线是暗色还是亮色
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if float(gray.mean()) >= 128:
        ink = val < dark_ink_v  # 浅底深字：暗像素是谱线
    else:
        ink = val > light_ink_v  # 深底浅字：亮像素是谱线

    colored = color_mask > 0
    to_fill = colored & ~ink
    if not np.any(to_fill):
        return image

    # 普通背景 = 非彩色、非谱线；用它估算背景色，再把高亮填回背景色
    normal = ~colored & ~ink
    if int(normal.sum()) < 100:
        bg = np.median(rgb.reshape(-1, 3), axis=0)
    else:
        bg = np.median(rgb[normal], axis=0)

    out = rgb.copy()
    out[to_fill] = bg.astype(np.uint8)
    return Image.fromarray(out)


def _snap_to_barline(value: float, bars: List[int], width: int) -> float:
    """把归一化位置 value 吸附到最近的小节线（归一化），无小节线时原样返回。"""
    if not bars:
        return value
    norm = [b / width for b in bars]
    return min(norm, key=lambda x: abs(x - value))


def _best_barline_seam(
    img_a: Image.Image,
    img_b: Image.Image,
    bars_a: List[int],
    bars_b: List[int],
    max_width: int = 600,
) -> Optional[Tuple[float, float]]:
    """在相邻两张截图中寻找同一根小节线作为拼接缝。

    返回 (right_of_a, left_of_b)，均为归一化（0..1）的小节线位置：
    a 的右裁剪边界 = right_of_a，b 的左裁剪边界 = left_of_b。
    找不到可靠的小节线对时返回 None。

    对每个 (a 中的小节线 p, b 中的小节线 q) 组合，计算其对应的重叠宽度
    d = (宽_a - p) + q，并比较 a 右 d 列与 b 左 d 列的内容，MSE 最小者为
    最佳拼接缝——这就把拼接位置锁定在小节线上。
    """
    wa, wb = img_a.width, img_b.width
    ga, ra = _to_gray_resized(img_a, max_width)
    gb, rb = _to_gray_resized(img_b, max_width)
    h = min(ga.shape[0], gb.shape[0])
    ga = ga[:h]
    gb = gb[:h]
    dwa, dwb = ga.shape[1], gb.shape[1]

    best: Optional[Tuple[float, float, float]] = None  # (err, p_norm, q_norm)
    for x_p in bars_a:  # 原图像素坐标
        p = int(round(x_p * ra))
        for x_q in bars_b:
            q = int(round(x_q * rb))
            d = (dwa - p) + q  # 该小节线对对应的重叠宽度（缩放后像素）
            if d < 8 or d >= min(dwa, dwb):
                continue
            err = float(
                np.mean(
                    (ga[:, -d:].astype(np.float64) - gb[:, :d].astype(np.float64)) ** 2
                )
            )
            if best is None or err < best[0]:
                best = (err, x_p / wa, x_q / wb)

    if best is None:
        return None
    return (best[1], best[2])


def compute_stitch_seams(
    images: List[Image.Image],
    max_width: int = 600,
    coefficient_horizontal: float = 0.7,
    coefficient_vertical: float = 0.8,
    note_rgb: Optional[Tuple[int, int, int]] = None,
    tolerance: float = 300.0,
    softness: float = 90.0,
) -> List[Tuple[float, float]]:
    """返回相邻截图之间的拼接缝，长度 len(images)-1。

    每条缝为 (right_of_left, left_of_right)，均归一化到 0..1：
    - right_of_left：左侧截图的右裁剪边界（应落在小节线上）；
    - left_of_right：右侧截图的左裁剪边界（应落在小节线上）。

    拼接缝优先选择两张截图中共有的小节线，从而保证拼接处一定在小节线上；
    无法检出可靠小节线对时回退到旧的盲 MSE 重叠偏移。
    """
    cleaned = [
        preprocess_for_detection(im, note_rgb, tolerance, softness) for im in images
    ]
    # 与 /api/detect_measures 使用同一套检测（含启发式回退），保证拼接缝的小节线
    # 一定出现在前端拿到的 measures 列表中。
    bars = [
        detect_measure_barlines(
            im,
            coefficient_horizontal=coefficient_horizontal,
            coefficient_vertical=coefficient_vertical,
        )
        for im in cleaned
    ]

    seams: List[Tuple[float, float]] = []
    for i in range(len(images) - 1):
        seam = _best_barline_seam(
            cleaned[i], cleaned[i + 1], bars[i], bars[i + 1], max_width
        )
        if seam is None:
            ga, _ = _to_gray_resized(cleaned[i], max_width)
            gb, _ = _to_gray_resized(cleaned[i + 1], max_width)
            o = _best_stitch_offset(ga, gb)
            left = _snap_to_barline(o, bars[i + 1], images[i + 1].width)
            right = _snap_to_barline(1.0 - o, bars[i], images[i].width)
            seam = (right, left)
        seams.append(seam)
    return seams


def layout_grid(
    images: List[Image.Image],
    content_w: int,
    margin: int,
    spacing: int,
    per_row: int = 0,
    scale: float = 1.0,
    align: str = "left",
    fill_rows: bool = True,
    row_header: Optional[Image.Image] = None,
) -> List[Tuple[List[Tuple[Image.Image, int, int, int, int]], int]]:
    """等列网格排版：每行固定条数，行内整体缩放填满内容宽。

    为什么不用 layout_rows：那边把每条当独立单元、按**原始像素宽**流水填充，
    于是「一条 3px 的残片也算一个单元」「一行能塞 5 条就塞 5 条，剩 2 条另起一行，
    右边空 990px」「整屏未切分的 1920 宽图被 fit_width 缩到 1574（高 237），
    和旁边原尺寸 289 的行混排」——实测 Burning 那份 PDF 行高差 20%、音符大小不一。

    这里的做法：
      · 条数 per_row 固定（0 = 自动，按中位条宽与目标缩放比反推）；
      · 同一行的所有条用**同一个缩放系数** f，行内比例不变，不会被压扁拉长；
      · f 上限 1.0（不放大，避免模糊），下限 0.35（异常行也不至于缩成一条线）；
      · 行末用像素补齐，右端严格对齐；
      · 行高取本行缩放后的最大高，行与行之间只差几个像素。

    返回与 layout_rows 相同结构：`[(行内项, 行高), ...]`，
    行内项为 `(img, x, w, h, dy)`。
    """
    if not images:
        return []

    if per_row <= 0:
        widths = sorted(im.width for im in images if im.width > 0) or [content_w]
        # 用中位数而不是均值：首尾残片、误检的窄条会把均值拉低
        med = float(widths[len(widths) // 2])
        target = max(1.0, med * max(0.05, scale))
        per_row = int(round(content_w / target))
    per_row = max(1, min(12, int(per_row)))

    rows: List[Tuple[List[Tuple[Image.Image, int, int, int, int]], int]] = []

    # 先切好行、算出每行原始总宽，再定缩放系数。
    #
    # 这一步踩过两次坑，记下来：
    # ① 最初按原始像素宽流水填满一行 → 行内音符大小乱跳（20% 行高差）。
    # ② 改成“每行固定 N 条 + 行内缩放到内容宽” → 只要各条宽度一致就很齐；但合并
    #    长谱切出来的小节是**按内容比例**排的（只有全休止符的空小节实测 94px，
    #    塞满十六分音符的 511px），固定 4 条一行的总宽能差一倍，行内缩放系数跟着
    #    差一倍，同一页上音符大小肉眼可见地不一致。
    #
    # 现在按印刷谱的做法：**按宽度自动排满一行**。行内一律同一系数（不会压扁），
    # 每行排到接近内容宽就换行，行数多少自动，但每行的缩放系数都贴着理想值 ——
    # 音符大小一致、右端也齐。`per_row` 此时是“理想行内小节数”，不是硬约束。
    hw = row_header.width if row_header is not None else 0
    if row_header is not None and len(images) >= 2:
        widths = sorted(im.width for im in images if im.width > 0)
        med = float(widths[len(widths) // 2]) if widths else content_w
        target = max(1, int(per_row or 4))
        f0 = content_w / float(max(1.0, target * med + hw))
        budget = content_w / max(f0, 1e-6)          # 一行能容纳的原始宽度
        chunks: List[List[Image.Image]] = []
        cur: List[Image.Image] = []
        curw = 0
        for im in images:
            w = max(1, im.width)
            if cur and curw + w + hw > budget * 1.03:
                chunks.append(cur)
                cur, curw = [im], w
            else:
                cur.append(im)
                curw += w
        if cur:
            chunks.append(cur)
    else:
        chunks = [images[i : i + per_row] for i in range(0, len(images), per_row)]

    # 行首谱号的宽度每行都要算进总宽，否则整行会超出内容宽、右端被切掉
    #
    # 末行均衡：按宽度流水填行时，最后一行常常只剩 1 条（实测 jAki 那支 23 条的视频
    # 前 11 行各 2 条、末行只有 1 条）。末行条数少 → 要放大 2.4 倍才能填满内容宽 →
    # 受 1.5 倍上限压制 → 右边留一大片白，看起来就是「排版没对齐」。
    # 单纯放宽上限会让末行音符明显大于其他行。
    #
    # 正解：**把总条数重新均分到各行**（行数由总宽度决定，条数按行均摊）。
    # 23 条 / 12 行 → 每行 2 条不够分（24>23），改成 23 条按 12 行摊：
    # 前 11 行 2 条、末行 1 条是必然的；这时改成 11 行（22 条）+ 末行 1 条仍不齐，
    # 于是把行数降到能整除的最近值：23 条 → 12 行不行就 11 行(21) + 剩 2 条…
    # 实际做法是「每行条数尽量平均，且末行条数 >= 首行条数-1」，用贪心重新分配。
    if len(chunks) >= 2:
        flat = [im for c in chunks for im in c]
        n_all = len(flat)
        n_rows = len(chunks)
        last_n = len(chunks[-1])
        # 只有「末行明显瘦」才重排，避免无谓打乱本来已经均匀的排版
        if last_n and last_n < max(2, n_all // n_rows):
            # 选一个行数：尽量让 n_all 能被分匀，同时行数不少于「按宽度算出的行数 - 1」，
            # 免得为了对齐把行数压太少、单行太挤。
            best_rows, best_worst = n_rows, None
            for r in range(max(2, n_rows - 1), n_rows + 2):
                base = n_all // r
                if base < 1:
                    continue
                # 这一分配下「最瘦一行」的条数（末行拿走余数，所以最瘦通常是末行或 =base）
                worst = base
                # 末行条数 = base + (n_all % r 若末行分到) —— 统一取 base，保守估计
                score = worst
                if best_worst is None or score > best_worst:
                    best_worst, best_rows = score, r
            if best_rows != n_rows:
                base = n_all // best_rows
                extra = n_all % best_rows
                new_chunks: List[List[Image.Image]] = []
                pos = 0
                for r in range(best_rows):
                    take = base + (1 if r < extra else 0)
                    if take <= 0:
                        continue
                    new_chunks.append(flat[pos:pos + take])
                    pos += take
                if pos < n_all and new_chunks:
                    new_chunks[-1].extend(flat[pos:])
                if new_chunks and all(new_chunks) and sum(len(c) for c in new_chunks) == n_all:
                    chunks = new_chunks

    totals = [sum(max(1, im.width) for im in c) + hw for c in chunks]
    f = (content_w / float(max(totals))) if totals and max(totals) > 0 else 1.0
    f = max(0.35, min(1.5, f))

    for chunk, total in zip(chunks, totals):
        # 每行各自缩放到内容宽：小节宽本来就按内容比例变化，只有行内系数能让
        # 左右两端都对齐；行与行之间因为“按宽度自动排满”，系数差异很小。
        row_f = f
        if fill_rows and total > 0:
            row_f = max(0.35, min(1.5, content_w / float(total)))
        items: List[Tuple[Image.Image, int, int]] = []
        used = 0
        if row_header is not None:
            hwd = max(1, int(round(row_header.width * row_f)))
            hhd = max(1, int(round(row_header.height * row_f)))
            items.append((row_header.resize((hwd, hhd), RESAMPLE), hwd, hhd))
            used += hwd
        for im in chunk:
            w = max(1, int(round(im.width * row_f)))
            h = max(1, int(round(im.height * row_f)))
            items.append((im.resize((w, h), RESAMPLE), w, h))
            used += w

        row_h = max(h for _, _, h in items)
        offset = 0
        if chunk is chunks[-1] and used < content_w:
            # 末行不满：按 align 落位（left/center/right）
            rest = content_w - used
            if align == "center":
                offset = max(0, rest // 2)
            elif align == "right":
                offset = max(0, rest)

        x = margin + offset
        out: List[Tuple[Image.Image, int, int, int, int]] = []
        for img, w, h in items:
            out.append((img, x, w, h, 0))
            x += w
        rows.append((out, row_h))
    return rows


def layout_rows(
    images: List[Image.Image],
    content_w: int,
    margin: int,
    spacing: int,
    fit_width: bool = True,
    align: str = "left",
    valign: str = "top",
) -> List[Tuple[List[Tuple[Image.Image, int, int, int, int]], int]]:
    """把图片从左到右排列、放满一行换行，返回 [(行内项, 行高), ...]。

    每个行内项为 (img, x, w, h, dy)。align 控制水平对齐（left/center/right），
    valign 控制同一行内不同高度图片的竖直对齐（top/center/bottom）。
    """
    rows: List[Tuple[List[Tuple[Image.Image, int, int, int, int]], int]] = []
    row: List[Tuple[Image.Image, int, int]] = []  # 暂存 (img, w, h)，x/dy 在换行时再定
    row_used = 0
    row_h = 0

    def flush() -> List[Tuple[Image.Image, int, int, int, int]]:
        nonlocal row, row_used
        offset = 0
        if align == "center" and row_used < content_w:
            offset = (content_w - row_used) // 2
        elif align == "right" and row_used < content_w:
            offset = content_w - row_used
        out: List[Tuple[Image.Image, int, int, int, int]] = []
        px = margin + offset
        for img, w, h in row:
            dy = 0
            if valign == "center":
                dy = (row_h - h) // 2
            elif valign == "bottom":
                dy = row_h - h
            out.append((img, px, w, h, dy))
            px += w
        row = []
        row_used = 0
        return out

    for img in images:
        w, h = img.size
        if fit_width and w > content_w:
            r = content_w / w
            w = content_w
            h = int(round(h * r))
            img = img.resize((w, h), RESAMPLE)
        if row and row_used + w > content_w:
            rows.append((flush(), row_h))
            row_h = 0
        row.append((img, w, h))
        row_used += w
        row_h = max(row_h, h)
    if row:
        rows.append((flush(), row_h))
    return rows


# 落盘 PDF 用的分辨率：PIL 据此把像素换成 PDF 点（页面边长 = 像素 × 72 / 150）。
# PDF Score 的坐标系也是 pt，导出 psz 时要用同一个数换算，所以这里只留这一个字面量。
PDF_RESOLUTION = 150.0


def build_pdf_from_images(
    images_dir: Path,
    output_pdf: Path,
    metadata: Optional[VideoMetadata] = None,
    page_width: int = 1654,   # aprox A4 a ~150 dpi
    page_height: int = 2339,
    orientation: str = "portrait",
    margin: int = 40,
    spacing: int = 25,
    bg_color: str = "white",
    text_color: str = "181818",
    align: str = "left",
    valign: str = "top",
    fit_width: bool = True,
    per_row: int = 0,
    scale: float = 1.0,
    title_lines: Optional[List[str]] = None,
    title_spacing: Optional[int] = None,
    source_url: Optional[str] = None,
    geometry: Optional[Dict[str, Any]] = None,
):
    """
    按小节排版生成 PDF：每行固定条数（等列网格），放满一页换页。
    第一页顶部是标题/作者页头，每页底部有页码。

    `geometry` 不为 None 时（原地清空后）填入这次排版的**像素坐标**：页面尺寸，以及每页每行的
    `{y, h, bars}`（行顶 y、行高 h、这一行各条竖条的左边界 x，最后再补最右一条）。
    「导出 psz」靠它把同一份排版换算成 PDF 点坐标写进 `score.json` —— 不要在别处重算排版。
    """
    image_paths = sorted(
        p for p in images_dir.glob("*.png") if not p.name.startswith("_")
    )
    if not image_paths:
        raise RuntimeError("没有可用于生成 PDF 的图像。")

    footer_height = 80

    if orientation == "landscape":
        page_width, page_height = page_height, page_width

    content_w = page_width - 2 * margin
    images = [Image.open(p).convert("RGB") for p in image_paths]

    # 行首谱号（合并流程才有）：贴到每一行最左边，让每行都从谱号开始。
    row_header: Optional[Image.Image] = None
    _hdr_path = images_dir / "_row_header.png"
    if _hdr_path.exists():
        try:
            row_header = Image.open(_hdr_path).convert("RGB")
        except Exception:
            row_header = None

    if title_lines is None and metadata is not None:
        title_lines = [
            ln for ln in [(metadata.display_title or "").strip(), (metadata.channel or "").strip()]
            if ln
        ]
    src_url = source_url if source_url is not None else (
        metadata.source_url if metadata is not None else None
    )

    rows = layout_grid(
        images, content_w, margin, spacing,
        per_row=per_row, scale=scale, align=align, row_header=row_header,
    )

    pages: List[Image.Image] = []
    page = Image.new("RGB", (page_width, page_height), bg_color)
    current_y = draw_first_page_header(
        page, title_lines, src_url, page_width, page_height, margin,
        text_color=text_color, title_spacing=title_spacing,
    )

    # 与 pages 一一对应：每页记下这一页各行的落点（像素），供导出 psz 换算成 pt。
    geo_pages: List[List[Dict[str, Any]]] = [[]]

    for row, row_h in rows:
        if current_y + row_h + margin + footer_height > page_height:
            pages.append(page)
            page = Image.new("RGB", (page_width, page_height), bg_color)
            current_y = margin
            geo_pages.append([])
        if row:
            # 行内各竖条首尾相接（layout_rows 里 px += w），所以小节线就是每条竖条的左边界 + 最后一条的右边界。
            # 行首谱号不是小节，算几何时要跳过它（否则 psz 里会多出一根假小节线）。
            body = row[1:] if row_header is not None else row
            if not body:
                body = row
            bars = [item[1] for item in body]
            bars.append(body[-1][1] + body[-1][2])
            geo_pages[-1].append({"y": current_y, "h": row_h, "bars": bars})
        for img, x, w, h, dy in row:
            page.paste(img, (x, current_y + dy))
        current_y += row_h + spacing

    pages.append(page)

    if geometry is not None:
        geometry.clear()
        geometry.update({
            "page_width": page_width,
            "page_height": page_height,
            "pages": geo_pages,
        })

    page_font = load_font(26)
    footer_color = hex_to_rgb(text_color)
    total = len(pages)
    for idx, page_img in enumerate(pages, start=1):
        draw = ImageDraw.Draw(page_img)
        label = f"{idx} / {total}"
        label_w, label_h = text_size(draw, label, page_font)
        footer_y = page_height - footer_height + (footer_height - label_h) // 2
        draw.text(
            ((page_width - label_w) / 2, footer_y),
            label,
            fill=footer_color,
            font=page_font,
        )

    pages[0].save(
        output_pdf,
        save_all=True,
        append_images=pages[1:],
        resolution=PDF_RESOLUTION,
    )

    return len(pages)


def _px_to_pt(value: float) -> float:
    return round(float(value) * 72.0 / PDF_RESOLUTION, 2)


def build_score_meta(
    geometry: Dict[str, Any], title: str = "", audio: Optional[Dict[str, Any]] = None
) -> Optional[Dict[str, Any]]:
    """把 `build_pdf_from_images` 记下的排版几何写成 PDF Score 的 `score.json`。

    · 坐标一律 **PDF 点（pt）、y 轴向上**：行 `y0` 取上沿（值大）、`y1` 取下沿（值小）。
    · 一行里相邻两条小节线之间是一个小节 —— BiliTabCapture 的 final 竖条本来就是按小节线切的，
      所以每条竖条正好一个小节，行的首尾两条竖线都要标（否则首尾小节会缺）。
    · `pages` 的顺序 / 张数必须与同一份 PDF 完全一致，PDF Score 会拿 PDF 的真实页数与尺寸覆盖它们。
    · `audio` 是包里那条音轨的 `{name, type}`（没有音频就给 None），只有标题 + 音频对齐要写时也传它。

    **每一行都只有两条小节线（= 每行一个小节）时**，那份 `systems/bars` 什么都没描述出来：
      · **有音频** → 仍旧写一份 score.json，但 `pages` 留空（只带标题与音频对齐）——
        PDF Score 的自动识别是无条件跑的、只跳过已经有行的页，所以留空就等于让它自己认小节线；
      · **没有音频** → 返回 None，包里就只有 PDF。
    """
    row_list = [row for rows in (geometry.get("pages") or []) for row in rows]
    has_bars = any(len(row.get("bars") or []) > 2 for row in row_list)
    if not has_bars and not audio:
        return None

    pages: List[Dict[str, Any]] = []
    if has_bars:
        page_w = _px_to_pt(geometry.get("page_width", 0))
        page_h_px = float(geometry.get("page_height", 0))
        for p_index, rows in enumerate(geometry.get("pages") or [], start=1):
            systems: List[Dict[str, Any]] = []
            for r_index, row in enumerate(rows, start=1):
                y = float(row.get("y", 0.0))
                h = float(row.get("h", 0.0))
                systems.append({
                    "id": f"sy_{p_index}_{r_index}",
                    "y0": _px_to_pt(page_h_px - y),
                    "y1": _px_to_pt(page_h_px - (y + h)),
                    "bars": [
                        {"id": f"br_{p_index}_{r_index}_{b_index}", "x": _px_to_pt(x)}
                        for b_index, x in enumerate(row.get("bars") or [], start=1)
                    ],
                })
            pages.append({"width": page_w, "height": _px_to_pt(page_h_px), "systems": systems})

    return {
        "version": 1,
        "title": title or "",
        "tags": [],
        "audio": {
            "name": (audio or {}).get("name", ""),
            "type": (audio or {}).get("type", ""),
            # 时长交给 PDF Score 自己探测（这边不解码音频），峰也一样现算。
            "duration": None,
            # 音频从 0 秒对齐第 1 小节：下下来的就是整条音轨，不做偏移。
            "startOffset": 0,
            "startPosition": 1,
        },
        "pages": pages,
        # 空段落表：PDF Score 会补一条 120 BPM 4/4 的「开头」段落，BiliTabCapture 拿不到速度信息。
        "segments": [],
        "jumps": [],
    }


def build_long_image(
    images_dir: Path,
    output_png: Path,
    page_width: int = 1654,
    margin: int = 40,
    spacing: int = 25,
    bg_color: str = "white",
    text_color: str = "181818",
    align: str = "left",
    valign: str = "top",
    fit_width: bool = True,
    per_row: int = 0,
    scale: float = 1.0,
    title_lines: Optional[List[str]] = None,
    title_spacing: Optional[int] = None,
    source_url: Optional[str] = None,
) -> int:
    """把图片按等列网格排版，输出一张竖向长图，返回长图高度（像素）。"""
    image_paths = sorted(
        p for p in images_dir.glob("*.png") if not p.name.startswith("_")
    )
    if not image_paths:
        raise RuntimeError("没有可用于生成长图的图像。")

    content_w = page_width - 2 * margin
    images = [Image.open(p).convert("RGB") for p in image_paths]
    row_header: Optional[Image.Image] = None
    _hdr_path = images_dir / "_row_header.png"
    if _hdr_path.exists():
        try:
            row_header = Image.open(_hdr_path).convert("RGB")
        except Exception:
            row_header = None
    rows = layout_grid(
        images, content_w, margin, spacing,
        per_row=per_row, scale=scale, align=align, row_header=row_header,
    )

    total_h = margin
    header_h = draw_first_page_header(
        Image.new("RGB", (1, 1)), title_lines, source_url, page_width, 2339, margin,
        text_color=text_color, title_spacing=title_spacing,
    )
    # 重新量一次页头高度（上面的占位图只是用来量文字高度）
    if title_lines or source_url:
        total_h = header_h
    else:
        total_h = margin

    for _, row_h in rows:
        total_h += row_h + spacing

    canvas = Image.new("RGB", (page_width, max(1, total_h)), bg_color)
    if title_lines or source_url:
        current_y = draw_first_page_header(
            canvas, title_lines, source_url, page_width, 2339, margin,
            text_color=text_color, title_spacing=title_spacing,
        )
    else:
        current_y = margin

    for row, row_h in rows:
        for img, x, w, h, dy in row:
            canvas.paste(img, (x, current_y + dy))
        current_y += row_h + spacing

    canvas.save(output_png)
    return canvas.height


def main():
    parser = argparse.ArgumentParser(
        description="Extrae tablatura de un video y genera un PDF con capturas."
    )

    parser.add_argument(
        "source",
        help="Bilibili URL（BV/av 号）或 ruta a archivo de video local",
    )

    parser.add_argument(
        "--output",
        default="tablatura.pdf",
        help="Nombre del PDF de salida (default: tablatura.pdf)",
    )

    parser.add_argument(
        "--title",
        default=None,
        help="Título a mostrar en la portada del PDF. Sobrescribe el título del video.",
    )

    parser.add_argument(
        "--channel",
        default=None,
        help="Canal o autor a mostrar en la portada del PDF. Sobrescribe el canal del video.",
    )

    parser.add_argument(
        "--sample-every",
        type=float,
        default=2.0,
        help="Tomar una captura cada X segundos (default: 2.0)",
    )

    parser.add_argument(
        "--crop-top-ratio",
        type=float,
        default=1.0,
        help="Compatibilidad: porcentaje superior a recortar (default: 1.0).",
    )

    parser.add_argument(
        "--crop-y-start",
        type=float,
        default=None,
        help="Inicio vertical del recorte, de 0.0 a 1.0. Útil para tabs abajo.",
    )

    parser.add_argument(
        "--crop-y-end",
        type=float,
        default=None,
        help="Final vertical del recorte, de 0.0 a 1.0. Útil para tabs abajo.",
    )

    parser.add_argument(
        "--crop-x-start",
        type=float,
        default=None,
        help="Inicio horizontal del recorte, de 0.0 a 1.0 (default: 0.0).",
    )

    parser.add_argument(
        "--crop-x-end",
        type=float,
        default=None,
        help="Final horizontal del recorte, de 0.0 a 1.0 (default: 1.0).",
    )

    parser.add_argument(
        "--hash-threshold",
        type=int,
        default=16,
        help="Compatibilidad: ya no se usa como criterio principal (default: 16)",
    )

    parser.add_argument(
        "--hash-size",
        type=int,
        default=12,
        help="Compatibilidad: ya no se usa como criterio principal (default: 12)",
    )

    parser.add_argument(
        "--diff-threshold",
        type=float,
        default=0.010,
        help="Máxima proporción de píxeles cambiados para considerar duplicado (default: 0.010)",
    )

    parser.add_argument(
        "--compare-window",
        type=int,
        default=1,
        help="Cantidad de capturas recientes contra las que comparar (default: 1)",
    )

    parser.add_argument(
        "--debug-diffs",
        action="store_true",
        help="Guarda imágenes de diff además de las imágenes normalizadas/enmascaradas.",
    )

    parser.add_argument(
        "--start",
        type=float,
        default=0.0,
        help="Segundo inicial desde donde procesar",
    )

    parser.add_argument(
        "--end",
        type=float,
        default=None,
        help="Segundo final hasta donde procesar",
    )

    parser.add_argument(
        "--keep-images",
        action="store_true",
        help="Si se pasa, conserva las capturas intermedias en una carpeta",
    )

    parser.add_argument(
        "--keep-comparison-images",
        action="store_true",
        help="Guarda las imágenes usadas para comparar duplicados. Muy útil para debug.",
    )

    parser.add_argument(
        "--save-cleaned",
        action="store_true",
        help="Guardar en el PDF las imágenes con la franja borrada en vez de las originales",
    )

    parser.add_argument(
        "--band-half-width",
        type=int,
        default=90,
        help="Medio ancho de la franja vertical a ignorar en píxeles (default: 90)",
    )

    parser.add_argument(
        "--min-band-pixels",
        type=int,
        default=20,
        help="Mínima concentración de píxeles azul/verde para detectar la franja (default: 20)",
    )

    parser.add_argument(
        "--target-tolerance",
        type=int,
        default=48,
        help="Tolerancia para detectar el color #ccd8f0 (default: 48)",
    )

    args = parser.parse_args()

    if args.start < 0:
        parser.error("--start 不能为负数")
    if args.end is not None and args.end <= args.start:
        parser.error("--end 必须大于 --start")
    if args.crop_y_start is not None or args.crop_y_end is not None:
        crop_y_start = args.crop_y_start if args.crop_y_start is not None else 0.0
        crop_y_end = args.crop_y_end if args.crop_y_end is not None else 1.0
    else:
        crop_y_start = 0.0
        crop_y_end = args.crop_top_ratio
    try:
        validate_crop_ratios(crop_y_start, crop_y_end)
    except ValueError as exc:
        parser.error(str(exc))

    crop_x_start = args.crop_x_start if args.crop_x_start is not None else 0.0
    crop_x_end = args.crop_x_end if args.crop_x_end is not None else 1.0
    try:
        validate_crop_x_ratios(crop_x_start, crop_x_end)
    except ValueError as exc:
        parser.error(str(exc))

    source = args.source
    output_pdf = Path(args.output).resolve()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        crops_dir = tmp_path / "crops"
        comparison_dir = tmp_path / "comparison" if args.keep_comparison_images else None

        if source.startswith("http://") or source.startswith("https://"):
            print("正在下载 Bilibili 视频...")
            video_path = download_bilibili_video(source, tmp_path)
            _meta, _duration = probe_bilibili_metadata(source)
            metadata = build_video_metadata(
                raw_title=_meta.raw_title,
                channel=_meta.channel,
                source_url=_meta.source_url,
                title_override=args.title,
                channel_override=args.channel,
            )
            downloaded_start_sec = 0.0
        else:
            video_path = Path(source).resolve()
            if not video_path.exists():
                raise FileNotFoundError(f"文件不存在：{video_path}")
            downloaded_start_sec = 0.0
            metadata = build_video_metadata(
                raw_title=args.title,
                channel=args.channel,
                source_url=None,
                title_override=args.title,
                channel_override=args.channel,
            )

        print(f"源视频：{video_path}")
        if metadata.display_title:
            print(f"PDF 标题：{metadata.display_title}")
        if metadata.channel:
            print(f"PDF 署名：{metadata.channel}")

        extract_start_sec = max(0.0, args.start - downloaded_start_sec)
        extract_end_sec = args.end - downloaded_start_sec if args.end is not None else None
        if downloaded_start_sec > 0:
            print(
                f"已从 {downloaded_start_sec:.2f}s 开始下载片段；"
                "从本地文件的 0.00s 开始处理。"
            )

        options = ExtractionOptions(
            sample_every_sec=args.sample_every,
            crop_y_start_ratio=crop_y_start,
            crop_y_end_ratio=crop_y_end,
            crop_x_start_ratio=crop_x_start,
            crop_x_end_ratio=crop_x_end,
            hash_threshold=args.hash_threshold,
            hash_size=args.hash_size,
            diff_threshold=args.diff_threshold,
            compare_window=args.compare_window,
            debug_diffs=args.debug_diffs,
            start_sec=extract_start_sec,
            end_sec=extract_end_sec,
            save_cleaned=args.save_cleaned,
            band_half_width=args.band_half_width,
            min_band_pixels=args.min_band_pixels,
            target_tolerance=args.target_tolerance,
        )

        stats = extract_unique_crops(
            video_path=video_path,
            crops_dir=crops_dir,
            comparison_dir=comparison_dir,
            sample_every_sec=options.sample_every_sec,
            crop_y_start_ratio=options.crop_y_start_ratio,
            crop_y_end_ratio=options.crop_y_end_ratio,
            crop_x_start_ratio=options.crop_x_start_ratio,
            crop_x_end_ratio=options.crop_x_end_ratio,
            hash_threshold=options.hash_threshold,
            hash_size=options.hash_size,
            diff_threshold=options.diff_threshold,
            compare_window=options.compare_window,
            debug_diffs=options.debug_diffs,
            start_sec=options.start_sec,
            end_sec=options.end_sec,
            save_cleaned=options.save_cleaned,
            band_half_width=options.band_half_width,
            min_band_pixels=options.min_band_pixels,
            target_tolerance=options.target_tolerance,
        )

        if stats.captures_kept == 0:
            raise RuntimeError("未提取到任何有效截图。")

        print("正在生成 PDF...")
        build_pdf_from_images(crops_dir, output_pdf, metadata=metadata)

        print(f"PDF 已生成于：{output_pdf}")

        if args.keep_images:
            final_crops = Path.cwd() / "capturas_tablatura"
            if final_crops.exists():
                shutil.rmtree(final_crops)
            shutil.copytree(crops_dir, final_crops)
            print(f"截图已保存到：{final_crops}")

        if args.keep_comparison_images and comparison_dir is not None:
            final_comparison = Path.cwd() / "debug_comparacion_tablatura"
            if final_comparison.exists():
                shutil.rmtree(final_comparison)
            shutil.copytree(comparison_dir, final_comparison)
            print(f"比较图像已保存到：{final_comparison}")


if __name__ == "__main__":
    main()
