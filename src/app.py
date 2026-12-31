import sys

import collections
import contextlib
import hashlib
import io
import json
import re
import shutil
import tempfile
import threading
import time
import uuid
import zipfile
import os
import webbrowser
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


class _NullStream(io.TextIOBase):
    """无控制台运行时的丢弃式输出，只接收不炸。"""

    def write(self, s):
        return len(s)

    def flush(self):
        pass


# v3.9：exe 改成 GUI 子系统（双击不再弹黑框）后，Windows 不分配控制台，
# sys.stdout / sys.stderr 会是 None。这份代码里到处是 print，一旦 None
# 就会 AttributeError 把服务直接打死（窗口都不给看）。所以先兜住。
if sys.stdout is None:
    sys.stdout = _NullStream()
if sys.stderr is None:
    sys.stderr = _NullStream()

import bili
import pdf_render
import tab_boost
import tab_dedupe
import tab_scroll
import tab_stitch
import numpy as np
from pdf_render import PDF_DPI_DEFAULT, PdfRenderError
from runtime_paths import data_dir, resource_dir
from flask import Flask, jsonify, render_template, request, send_file, send_from_directory
from werkzeug.utils import secure_filename
from PIL import Image, ImageOps

from tab_extractor import (
    ExtractionOptions,
    ExtractionStats,
    RESAMPLE,
    VideoMetadata,
    build_long_image,
    build_pdf_from_images,
    build_score_meta,
    build_video_metadata,
    compute_stitch_seams,
    detect_measure_barlines,
    download_bilibili_video,
    extract_bilibili_id,
    extract_note_mask,
    extract_unique_crops,
    find_audio_file,
    find_video_file,
    get_video_duration,
    hex_to_rgb,
    normalize_bilibili_url,
    preprocess_for_detection,
    probe_bilibili_metadata,
    refine_barlines,
    save_video_frame,
    split_into_measures,
    trim_background_edges,
    validate_crop_ratios,
    validate_crop_x_ratios,
)


ROOT_DIR = data_dir()
CACHE_DIR = ROOT_DIR / "BiliTabCapture_cache"
UPLOADS_DIR = CACHE_DIR / "uploads"
PREVIEWS_DIR = CACHE_DIR / "previews"
RUNS_DIR = CACHE_DIR / "runs"


def _log_launch(msg):
    """把启动/退出过程写进 cache/launch.log。

    exe 现在没有控制台，任何 print 都进了黑洞（sys.stdout 是丢弃流）。
    出了「双击没反应」这种问题时，没有这份日志就只能靠猜。
    """
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with (CACHE_DIR / "launch.log").open("a", encoding="utf-8") as f:
            f.write("%s %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg))
    except Exception:
        pass


def _open_browser(url):
    """打开默认浏览器。返回是否成功，失败原因写进 launch.log。

    GUI 子系统下 webbrowser 失败是**完全静默**的（没有 stderr 可看），
    所以这里用 ShellExecute 优先（等价于双击一个链接），失败再回退。
    """
    if os.name == "nt":
        try:
            os.startfile(url)          # ShellExecute，最贴近"双击链接"
            _log_launch("已用 ShellExecute 打开 " + url)
            return True
        except Exception as exc:
            _log_launch("ShellExecute 失败：%r" % (exc,))
    try:
        ok = webbrowser.open(url)
        _log_launch("webbrowser.open -> %s" % ok)
        return bool(ok)
    except Exception as exc:
        _log_launch("webbrowser 失败：%r" % (exc,))
        return False

# 「导入体检」状态：单实例，前端轮询。放这里是因为它只依赖内存，不需要持久化。
PROBE_STATE: Dict[str, Any] = {"state": "idle", "result": None, "error": None,
                               "started": 0.0, "source_id": None}
PROBE_LOCK = threading.Lock()


def _probe_video_path(source: Dict[str, Any]) -> Path:
    """体检用的视频文件。B 站源若还没下载过，就先下载（与预览同一条路径）。"""
    if source["type"] == "bilibili":
        cached = Path(source.get("video_path") or "")
        base = Path(source.get("cache_dir")) if source.get("cache_dir") else cached.parent
        if cached and cached.exists():
            return cached
        return download_bilibili_video(source["url"], base, with_audio=True)
    return Path(source["path"])


def run_probe_job(source_id: str, start_sec: float, end_sec: Optional[float],
                  crop: Optional[Dict[str, Any]] = None) -> None:
    """后台线程跑体检。前端轮询 /api/probe 拿结果。

    传了 crop（用户手动框好的谱区）时，只在该框内推荐采样/阈值，不改裁剪框。
    """
    try:
        source = source_or_error(source_id)
        video = _probe_video_path(source)
        print(f"[体检] {video}" + ("（用户裁框）" if crop else ""))
        result = tab_boost.probe(video, start_sec=start_sec, end_sec=end_sec, crop=crop)
        with PROBE_LOCK:
            PROBE_STATE.update(state="done" if result.get("ok") else "error",
                               result=result,
                               error=None if result.get("ok") else
                               " ".join(result.get("notes") or ["体检失败"]),
                               finished=time.time())
        print("[体检] 完成 " + str(result.get("timing")))
    except Exception as exc:
        with PROBE_LOCK:
            PROBE_STATE.update(state="error", result=None, error=str(exc),
                               finished=time.time())
        print(f"[体检] 失败：{exc}")


def hash_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """SHA-256 of a file's content, used as the local-video cache key."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bilibili_cache_dir(bvid: str) -> Path:
    return CACHE_DIR / "bv" / bvid


def local_cache_dir(file_hash: str) -> Path:
    return CACHE_DIR / "local" / file_hash


def image_cache_dir(file_hash: str) -> Path:
    """单张图片的哈希缓存目录（存原图 crop 与 state.json）。"""
    return CACHE_DIR / "img" / file_hash


def pdf_cache_dir(file_hash: str) -> Path:
    """PDF 的哈希缓存目录（存 master.pdf、逐页渲染图与 state.json）。"""
    return CACHE_DIR / "pdf" / file_hash


def _cache_clearable(cache_dir: Path) -> bool:
    """仅允许清除已知的缓存子目录，避免越界删除。"""
    try:
        cache_dir = cache_dir.resolve()
        root = CACHE_DIR.resolve()
        rel = cache_dir.relative_to(root)
    except (OSError, ValueError):
        return False
    return rel.parts and rel.parts[0] in {"bv", "local", "img", "pdf"}


def has_restorable_cache(cache_dir: Path, state: Optional[Dict[str, Any]] = None) -> bool:
    """是否有可“恢复进度”的内容 = 截图(captures+png) 或 保存过的第2步参数(params2)。

    截图前若只调过第2步参数(写进 params2)也算命中，导回时可弹“恢复/从新开始”。
    """
    if state is None:
        state = load_state_json(cache_dir)
    return _has_images(cache_dir, state) or _has_params(state)


def _has_images(cache_dir: Path, state: Optional[dict]) -> bool:
    if not state or not state.get("captures"):
        return False
    crops = cache_dir / "crops"
    files = (state.get("captures") or [])
    if not files:
        return False
    return any((crops / (f.get("file") or "")).exists() for f in files)


def _has_params(state: Optional[dict]) -> bool:
    if not state:
        return False
    p2 = state.get("params2")
    return isinstance(p2, dict) and any(
        p2.get(k) not in (None, PARAMS2_DEFAULTS.get(k)) for k in p2
    )


def load_state_json(cache_dir: Path) -> Optional[Dict[str, Any]]:
    p = cache_dir / "state.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def save_state_json(cache_dir: Path, data: Dict[str, Any]) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "state.json").write_text(
        json.dumps(data, ensure_ascii=False), encoding="utf-8"
    )


def job_crops_dir(job_id: str) -> Path:
    """Crops dir for a job: cache-keyed sources persist under the cache dir."""
    with STORE_LOCK:
        job = JOBS.get(job_id)
    if job and job.get("crops_dir"):
        return Path(job["crops_dir"])
    return RUNS_DIR / job_id / "crops"


def current_version() -> str:
    """从本地 VERSION 文件读取当前版本号（打包时该文件会随资源一并打包）。"""
    candidates = [resource_dir() / "VERSION", ROOT_DIR / "VERSION", Path(__file__).resolve().parent / "VERSION"]
    for p in candidates:
        try:
            text = p.read_text(encoding="utf-8").strip()
            if text:
                return text
        except OSError:
            continue
    return "0.0"


APP_VERSION = current_version()

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".m4s"}
ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}
ALLOWED_PDF_EXTENSIONS = {".pdf"}


def load_rendered_pages(pdf_path: Path, pages_dir: Path, dpi: int) -> List[Dict[str, Any]]:
    """把 PDF 逐页渲染成 pages_dir/page_XXXX.png，返回按页序的清单。

    每项：{"file","url","t","w","h","page"}；page 为 1 基页码，供卡片显示。
    """
    rendered = pdf_render.render_pdf_pages(pdf_path, pages_dir, dpi=dpi, prefix="page")
    pages = []
    for item in rendered:
        pages.append({
            "file": item["file"],
            "url": "",
            "t": 0.0,
            "w": item["w"],
            "h": item["h"],
            "page": item["index"] + 1,
        })
    return pages


def read_capture_dpi(value: Any) -> int:
    """第 2 步的 PDF 渲染 DPI（存进 params2，可恢复）。"""
    return pdf_render.clamp_dpi(value, PDF_DPI_DEFAULT)


def _pages_complete(pages_dir: Path, total_pages: int) -> bool:
    """cache/pages 里是否已按当前 DPI 渲染齐全部页面（缺页则需重渲）。"""
    if not pages_dir.exists():
        return False
    for i in range(1, total_pages + 1):
        if not (pages_dir / f"page_{i:04d}.png").exists():
            return False
    return True


MIN_SPLIT_PX = 30  # 横向分割后每段的最小绝对像素高度（与前端保持一致）

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024 * 1024

SOURCES: Dict[str, Dict[str, Any]] = {}
JOBS: Dict[str, Dict[str, Any]] = {}
STORE_LOCK = threading.Lock()

#: 每个 job 的小节去重结果（保留多少、删了多少、用了哪一档），供界面显示。
DEDUPE_REPORT: Dict[str, Dict[str, Any]] = {}

BILIBILI_LOGIN_LOCK = threading.Lock()
BILIBILI_LOGIN: Dict[str, Any] = {"status": "idle", "qr": None, "message": None}
BILIBILI_LOGIN_TOKEN: Optional[str] = None


def bilibili_cookie_path() -> Path:
    # 所有平台统一由 bili 模块管理的 cookie.txt。
    return bili.COOKIE_PATH


def run_bilibili_login_worker(token: str) -> None:
    """全平台统一的 B 站扫码登录。"""
    try:
        qrcode_key, qr_data_uri = bili.qrcode_login_generate()
    except Exception as exc:
        with BILIBILI_LOGIN_LOCK:
            if BILIBILI_LOGIN_TOKEN == token:
                BILIBILI_LOGIN.update(status="error", qr=None, message=f"无法生成二维码：{exc}")
        return

    with BILIBILI_LOGIN_LOCK:
        if BILIBILI_LOGIN_TOKEN != token:
            return
        BILIBILI_LOGIN.update(qr=qr_data_uri, message="请用哔哩哔哩扫描二维码登录")

    try:
        cookie = bili.qrcode_login_poll(qrcode_key)
    except Exception as exc:
        with BILIBILI_LOGIN_LOCK:
            if BILIBILI_LOGIN_TOKEN == token:
                BILIBILI_LOGIN.update(status="error", qr=None, message=str(exc))
        return

    bili.write_cookie(cookie)
    with BILIBILI_LOGIN_LOCK:
        if BILIBILI_LOGIN_TOKEN == token:
            BILIBILI_LOGIN.update(status="success", qr=None, message="登录成功。")
    return


def ensure_cache_dirs() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for directory in (UPLOADS_DIR, PREVIEWS_DIR, RUNS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def cleanup_orphan_transient() -> int:
    """删除“孤儿”中间产物：目录因没有对应的内存 source/job 而不被任何生命周期引用。

    runs/uploads/previews 只作为本机操作中的中间步骤(生成中的 final 分片、待导出的
    PDF/长图、预览缩略图、上传中转)，不参与持久缓存恢复(那是 bv/local/img)。
    干净的判据是状态而非时间：一旦其所属的 job/source 已结束(不在内存 SOURCES/JOBS)，
    该产物即为孤儿，可安全删除。返回清理的目录数。
    """
    with STORE_LOCK:
        live_source_ids = {str(s.get("id")) for s in SOURCES.values()}
        live_job_ids = set(JOBS.keys())
    removed = 0

    # uploads/<source_id>: 仅当该 source 已不存在且目录非空时清理。
    for d in UPLOADS_DIR.glob("*/"):
        if d.is_dir() and d.name not in live_source_ids:
            shutil.rmtree(d, ignore_errors=True)
            removed += 1

    # previews: 顶层 <sourceid>_<ms>_<rand>.jpg 及 <sourceid>/(video) 均为该 source 的临时帧。
    for f in PREVIEWS_DIR.glob("*.jpg"):
        sid = (f.name or "").split("_", 1)[0]
        if sid not in live_source_ids:
            f.unlink(missing_ok=True)
            removed += 1
    for d in PREVIEWS_DIR.glob("*/"):
        if d.is_dir() and d.name not in live_source_ids:
            shutil.rmtree(d, ignore_errors=True)
            removed += 1

    # runs/<job_id>: 当前无内存 job 引用即是孤儿。
    for d in RUNS_DIR.glob("*/"):
        if d.is_dir() and d.name not in live_job_ids:
            shutil.rmtree(d, ignore_errors=True)
            removed += 1
    return removed


def cleanup_source_transient(source_id: str) -> None:
    """某源开始新一轮处理时的流程残档清理（基于生命周期状态）。

    预览缩略图由 /api/preview 每次按需重建，无需长期保留；在同一 source 下删掉即可。
    持久缓存(bv/local/img)不在此清理范围。
    """
    for f in PREVIEWS_DIR.glob(f"{source_id}_*.jpg"):
        f.unlink(missing_ok=True)
    vdir = PREVIEWS_DIR / source_id
    if vdir.exists():
        shutil.rmtree(vdir, ignore_errors=True)


def evict_superseded_jobs(source_id: str, keep_job_id: Optional[str] = None, run_dir_name: Optional[str] = None) -> None:
    """同源重新处理时代替式清理。

    当一个 job(为该 source)再次发起,旧的同源已完成 job 即被取代：移除其 runs 目录、
    从内存 JOBS 摘除，让 runs/ 不会同一 source 多次累积。
    keep_job_id: 若给，则跳过新保留的 job。
    run_dir_name：job 对应的 runs/<name>(缺省由 JOBS[crops?]推断)。
    """
    with STORE_LOCK:
        stale = []
        for jid, job in JOBS.items():
            if run_dir_name and jid == run_dir_name:
                continue
            if keep_job_id and jid == keep_job_id:
                continue
            if job.get("source_id") != source_id:
                continue
            if job.get("status") in ("queued", "running", "downloading"):
                continue  # 仍在进行中的不可删
            stale.append(jid)
        for jid in stale:
            JOBS.pop(jid, None)
        stale_dirs = list(stale)
    # 等在释放 STORE_LOCK 后再删盘
    for jid in stale_dirs:
        d = RUNS_DIR / jid
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)

def metadata_to_dict(metadata: VideoMetadata) -> Dict[str, Optional[str]]:
    return {
        "raw_title": metadata.raw_title,
        "display_title": metadata.display_title,
        "channel": metadata.channel,
        "source_url": metadata.source_url,
    }


def metadata_from_dict(data: Dict[str, Any]) -> VideoMetadata:
    return VideoMetadata(
        raw_title=data.get("raw_title"),
        display_title=data.get("display_title"),
        channel=data.get("channel"),
        source_url=data.get("source_url"),
    )


def json_error(message: str, status: int = 400):
    return jsonify({"error": message}), status


def parse_float(value: Any, field_name: str, default: Optional[float] = None) -> float:
    if value in (None, ""):
        if default is None:
            raise ValueError(f"{field_name} 不能为空")
        return default
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} 必须是数字") from exc


def parse_optional_float(value: Any, field_name: str) -> Optional[float]:
    if value in (None, ""):
        return None
    return parse_float(value, field_name)


def parse_bool(value: Any) -> bool:
    return value is True or str(value).lower() in {"1", "true", "yes", "on"}


def parse_hex_color(value: Any, default: str = "#181818") -> str:
    value = (value or "").strip()
    if re.fullmatch(r"#[0-9a-fA-F]{6}", value):
        return value
    if re.fullmatch(r"[0-9a-fA-F]{6}", value):
        return "#" + value
    return default


def parse_optional_note_color(value: Any) -> Optional[Tuple[int, int, int]]:
    """解析音符颜色；为空或非法时返回 None（表示不按音符颜色二值化）。"""
    value = (value or "").strip()
    if re.fullmatch(r"#[0-9a-fA-F]{6}", value):
        return hex_to_rgb(value)
    if re.fullmatch(r"[0-9a-fA-F]{6}", value):
        return hex_to_rgb("#" + value)
    return None


def append_job_log(job_id: str, text: str) -> None:
    text = text.replace("\r", "\n")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return
    with STORE_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return
        job["logs"].extend(lines)
        job["logs"] = job["logs"][-300:]


def update_job(job_id: str, **updates: Any) -> None:
    with STORE_LOCK:
        job = JOBS.get(job_id)
        if job:
            job.update(updates)


class JobLogWriter:
    def __init__(self, job_id: str):
        self.job_id = job_id

    def write(self, text: str) -> int:
        append_job_log(self.job_id, text)
        return len(text)

    def flush(self) -> None:
        pass


def make_progress_callback(job_id: str):
    def progress(phase: str, stats: ExtractionStats) -> None:
        update_job(job_id, phase=phase, stats=stats.to_dict(), updated_at=time.time())

    return progress


def source_or_error(source_id: str) -> Dict[str, Any]:
    with STORE_LOCK:
        source = SOURCES.get(source_id)
    if source is None:
        raise ValueError("未知的视频源，请先导入视频。")
    return source


_INVALID_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def safe_output_name(value: str, ext: str) -> str:
    # 保留中文等 Unicode，只替换 Windows 文件名不允许的字符。
    filename = _INVALID_FILENAME_CHARS.sub("_", (value or "tablatura.pdf").strip()).strip(" .")
    # 只去掉结尾的 .pdf/.png 扩展名（保留标题中其它位置的「.」）。
    for existing in (".pdf", ".png"):
        if filename.lower().endswith(existing):
            filename = filename[: -len(existing)]
            break
    if not filename:
        filename = "tablatura"
    return filename + ext


def safe_pdf_name(value: str) -> str:
    return safe_output_name(value, ".pdf")


def cached_remote_preview_video(source: Dict[str, Any]) -> Path:
    # 仅 B 站远程源需要先下载再取帧；本地文件直接返回路径。
    preview_dir = PREVIEWS_DIR / source["id"] / "video"
    preview_dir.mkdir(parents=True, exist_ok=True)

    existing = find_video_file(preview_dir)
    if existing is not None:
        return existing

    if source["type"] == "bilibili":
        return download_bilibili_video(source["url"], preview_dir, quality=16)

    raise RuntimeError(f"不支持的远程源类型：{source.get('type')}")


def run_capture_job(job_id: str, payload: Dict[str, Any]) -> None:
    log_writer = JobLogWriter(job_id)
    with contextlib.redirect_stdout(log_writer), contextlib.redirect_stderr(log_writer):
        try:
            source = source_or_error(payload["source_id"])
            start_sec = parse_float(payload.get("start"), "start", 0.0)
            end_sec = parse_optional_float(payload.get("end"), "end")
            if start_sec < 0:
                raise ValueError("开始时间必须大于等于 0")
            if end_sec is not None and end_sec <= start_sec:
                raise ValueError("结束时间必须大于开始时间")

            crop_y_start = parse_float(payload.get("crop_y_start"), "crop_y_start", 0.0)
            crop_y_end = parse_float(payload.get("crop_y_end"), "crop_y_end", 1)
            crop_x_start = parse_float(payload.get("crop_x_start"), "crop_x_start", 0.0)
            crop_x_end = parse_float(payload.get("crop_x_end"), "crop_x_end", 1.0)
            validate_crop_ratios(crop_y_start, crop_y_end)
            validate_crop_x_ratios(crop_x_start, crop_x_end)

            options = ExtractionOptions(
                sample_every_sec=parse_float(payload.get("sample_every"), "sample_every", 2.0),
                crop_y_start_ratio=crop_y_start,
                crop_y_end_ratio=crop_y_end,
                crop_x_start_ratio=crop_x_start,
                crop_x_end_ratio=crop_x_end,
                diff_threshold=parse_float(payload.get("diff_threshold"), "diff_threshold", 0.010),
                compare_window=int(parse_float(payload.get("compare_window"), "compare_window", 1)),
                debug_diffs=parse_bool(payload.get("debug_diffs")),
                start_sec=start_sec,
                end_sec=end_sec,
                save_cleaned=parse_bool(payload.get("save_cleaned")),
                band_half_width=int(parse_float(payload.get("band_half_width"), "band_half_width", 90)),
                min_band_pixels=int(parse_float(payload.get("min_band_pixels"), "min_band_pixels", 20)),
                target_tolerance=int(parse_float(payload.get("target_tolerance"), "target_tolerance", 48)),
            )

            # 保留全部帧：不按差异去重（diff_threshold=0），每隔采样间隔的每帧都保留。
            if parse_bool(payload.get("keep_all")):
                options.diff_threshold = 0.0

            # 自动匹配判定的版式（static / flip / scroll）。只用来决定「去重兜底」开不开：
            # 静止谱面本来就该只留 1~2 张，兜底反而会把它拆成一堆差 0.1% 的重复图。
            probe_mode = str(payload.get("mode") or "").strip().lower()

            run_dir = RUNS_DIR / job_id
            cache_dir = Path(source["cache_dir"]) if source.get("cache_dir") else None
            if cache_dir is not None:
                # Cache-keyed sources (bilibili / local): persist crops under the cache dir.
                download_dir = cache_dir
                crops_dir = cache_dir / "crops"
                comparison_dir = cache_dir / "comparison" if options.debug_diffs else None
                crops_dir.mkdir(parents=True, exist_ok=True)
            else:
                download_dir = run_dir / "download"
                crops_dir = run_dir / "crops"
                comparison_dir = run_dir / "comparison" if options.debug_diffs else None
                run_dir.mkdir(parents=True, exist_ok=True)

            # 每次重新生成截图前清空上一次运行遗留的旧截图，避免调整起止时间再次
            # “生成图片”时把上一批已不生效的图片一起收集进来造成残留。
            for old in crops_dir.glob("*.png"):
                old.unlink(missing_ok=True)
            (crops_dir / "times.json").unlink(missing_ok=True)

            update_job(job_id, status="running", phase="downloading", updated_at=time.time())

            source_metadata = metadata_from_dict(source["metadata"])
            if source["type"] == "bilibili":
                video_path = Path(source.get("video_path") or "")
                if not video_path.exists():
                    print("正在下载 Bilibili 视频...")
                    video_path = download_bilibili_video(source["url"], download_dir, with_audio=True)
                downloaded_start_sec = 0.0
                metadata = build_video_metadata(
                    raw_title=source_metadata.raw_title,
                    channel=source_metadata.channel,
                    source_url=source_metadata.source_url,
                    title_override=payload.get("title"),
                    channel_override=payload.get("channel"),
                )
            else:
                video_path = Path(source["path"])
                downloaded_start_sec = 0.0
                metadata = build_video_metadata(
                    raw_title=source_metadata.raw_title,
                    channel=source_metadata.channel,
                    source_url=None,
                    title_override=payload.get("title"),
                    channel_override=payload.get("channel"),
                )

            extract_start_sec = max(0.0, options.start_sec - downloaded_start_sec)
            extract_end_sec = (
                options.end_sec - downloaded_start_sec
                if options.end_sec is not None
                else None
            )

            update_job(job_id, phase="extracting", updated_at=time.time())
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
                start_sec=extract_start_sec,
                end_sec=extract_end_sec,
                save_cleaned=options.save_cleaned,
                band_half_width=options.band_half_width,
                min_band_pixels=options.min_band_pixels,
                target_tolerance=options.target_tolerance,
                progress_callback=make_progress_callback(job_id),
                allow_dedup_fallback=(probe_mode != "static"),
            )
            if stats.captures_kept == 0:
                raise RuntimeError("未能提取到有效画面。")

            times = {}
            times_path = crops_dir / "times.json"
            if times_path.exists():
                try:
                    with times_path.open("r", encoding="utf-8") as fh:
                        times = json.load(fh)
                except (OSError, ValueError):
                    times = {}

            captures = []
            for p in sorted(crops_dir.glob("*.png")):
                t = float(times.get(p.name, 0.0))
                try:
                    with Image.open(p) as img:
                        w, h = img.size
                except Exception:
                    w, h = 0, 0
                captures.append(
                    {
                        "file": p.name,
                        "url": f"/api/captures/{job_id}/{p.name}",
                        "t": t,
                        "w": w,
                        "h": h,
                    }
                )

            capture_params = {
                "crop_x_start": options.crop_x_start_ratio,
                "crop_x_end": options.crop_x_end_ratio,
                "crop_y_start": options.crop_y_start_ratio,
                "crop_y_end": options.crop_y_end_ratio,
                "diff_threshold": options.diff_threshold,
                "band_half_width": options.band_half_width,
                "compare_window": options.compare_window,
                "min_band_pixels": options.min_band_pixels,
                "target_tolerance": options.target_tolerance,
            }

            update_job(
                job_id,
                status="done",
                phase="done",
                stats=stats.to_dict(),
                captures=captures,
                video_path=str(video_path),
                capture_params=capture_params,
                metadata=metadata_to_dict(metadata),
                updated_at=time.time(),
            )
            if cache_dir is not None:
                update_job(
                    job_id,
                    crops_dir=str(crops_dir),
                    cache_dir=str(cache_dir),
                )
                save_state_json(
                    cache_dir,
                    {
                        "captures": captures,
                        "capture_params": capture_params,
                        "metadata": metadata_to_dict(metadata),
                    },
                )
            print(f"已生成 {len(captures)} 张截图。")
        except Exception as exc:
            update_job(
                job_id,
                status="error",
                phase="error",
                error=str(exc),
                updated_at=time.time(),
            )
            print(f"错误：{exc}")


def start_image_capture(source: Dict[str, Any], payload: Dict[str, Any]):
    """图片源不走视频提取，直接按裁剪参数切一张截图、立即产出任务。

    PDF 源同路复用：按 crop* 裁切每一页渲染图，一页一张截图 = 第 3 步一张卡片。
    """
    crop_y_start = parse_float(payload.get("crop_y_start"), "crop_y_start", 0.0)
    crop_y_end = parse_float(payload.get("crop_y_end"), "crop_y_end", 1)
    crop_x_start = parse_float(payload.get("crop_x_start"), "crop_x_start", 0.0)
    crop_x_end = parse_float(payload.get("crop_x_end"), "crop_x_end", 1.0)
    validate_crop_ratios(crop_y_start, crop_y_end)
    validate_crop_x_ratios(crop_x_start, crop_x_end)

    job_id = uuid.uuid4().hex
    # 重新生成即取代旧的同源已完成 job；并发中在进行的保留。
    evict_superseded_jobs(source["id"], run_dir_name=job_id)
    cleanup_source_transient(source["id"])
    run_dir = RUNS_DIR / job_id
    # 有缓存目录的源（图片/PDF）把截图持久化到 cache/crops，历史记录与恢复才拿得到；
    # 与视频源同一约定：job 的 crops_dir 指向缓存目录。
    cache_dir = Path(source["cache_dir"]) if source.get("cache_dir") else None
    crops_dir = (cache_dir / "crops") if cache_dir is not None else (run_dir / "crops")
    crops_dir.mkdir(parents=True, exist_ok=True)

    metadata = metadata_from_dict(source.get("metadata", {}))
    is_pdf = source.get("type") == "pdf"
    dpi = parse_float(payload.get("pdf_dpi"), "pdf_dpi", PDF_DPI_DEFAULT)

    captures: List[Dict[str, Any]] = []
    if is_pdf:
        # 页码区间（1 基，闭区间）：与视频的起止时间同一套交互，只是单位换成页。
        total_pages = pdf_render.pdf_page_count(Path(source["path"]))
        start_page = int(parse_float(payload.get("start_page"), "start_page", 1))
        end_page = int(parse_float(payload.get("end_page"), "end_page", total_pages))
        start_page = max(1, min(start_page, total_pages))
        end_page = max(start_page, min(end_page, total_pages))

        if not payload.get("pdf_dpi") and source.get("pdf_dpi"):
            dpi = parse_float(source.get("pdf_dpi"), "pdf_dpi", PDF_DPI_DEFAULT)
        dpi = pdf_render.clamp_dpi(dpi)

        # 渲染缓存：整份 PDF 按当前 DPI 渲染到 cache/pages，换区间/重生成都不必重渲。
        pages_dir = (cache_dir / "pages") if cache_dir is not None else crops_dir
        stamp = pages_dir / f".dpi{dpi}.txt"
        with tempfile.TemporaryDirectory() as tmp:
            if cache_dir is not None and not (stamp.exists() and _pages_complete(pages_dir, total_pages)):
                shutil.rmtree(pages_dir, ignore_errors=True)
                load_rendered_pages(Path(source["path"]), pages_dir, dpi)
                stamp.write_text(str(dpi), encoding="utf-8")
            source_pages = pages_dir if cache_dir is not None else Path(tmp)
            if cache_dir is None:
                load_rendered_pages(Path(source["path"]), source_pages, dpi)

            # 重新生成本源：先清掉上一批截图，避免改页码范围后留下不再生效的旧页。
            for old in crops_dir.glob("page_*.png"):
                old.unlink(missing_ok=True)

            for page_no in range(start_page, end_page + 1):
                page_file = source_pages / f"page_{page_no:04d}.png"
                if not page_file.exists():
                    continue
                img = Image.open(page_file).convert("RGB")
                w, h = img.size
                box = (
                    int(round(w * crop_x_start)),
                    int(round(h * crop_y_start)),
                    int(round(w * crop_x_end)),
                    int(round(h * crop_y_end)),
                )
                img = img.crop(box)
                out_name = f"page_{page_no:04d}.png"
                img.save(crops_dir / out_name)
                captures.append({
                    "file": out_name,
                    "url": f"/api/captures/{job_id}/{out_name}",
                    "t": 0.0,
                    "w": img.width,
                    "h": img.height,
                    "page": page_no,
                })
        if not captures:
            raise ValueError("所选页码范围没有可用页面。")
    else:
        image = Image.open(source["path"]).convert("RGB")
        w, h = image.size
        box = (
            int(round(w * crop_x_start)),
            int(round(h * crop_y_start)),
            int(round(w * crop_x_end)),
            int(round(h * crop_y_end)),
        )
        image = image.crop(box)
        out_name = "crop_0000_t00000.png"
        image.save(crops_dir / out_name)
        captures.append({
            "file": out_name,
            "url": f"/api/captures/{job_id}/{out_name}",
            "t": 0.0,
            "w": image.width,
            "h": image.height,
        })

    stats = ExtractionStats(captures_kept=len(captures)).to_dict()
    with STORE_LOCK:
        JOBS[job_id] = {
            "id": job_id,
            "source_id": source["id"],
            "status": "done",
            "phase": "done",
            "logs": [f"已从 PDF 生成 {len(captures)} 张（每页一张）。" if is_pdf else "已导入图片。"],
            "stats": stats,
            "captures": captures,
            "metadata": metadata_to_dict(metadata),
            "error": None,
            "pdf_url": None,
            "created_at": time.time(),
            "updated_at": time.time(),
        }
        if cache_dir is not None:
            JOBS[job_id]["crops_dir"] = str(crops_dir)
            JOBS[job_id]["cache_dir"] = str(cache_dir)

    # 持久化截图态：历史记录/恢复进度都依赖 cache/crops + state.json。
    if cache_dir is not None:
        state = load_state_json(cache_dir) or {}
        state["captures"] = captures
        state["images"] = restore_images({"captures": captures})
        state["metadata"] = state.get("metadata") or metadata_to_dict(metadata)
        if is_pdf:
            state["pdf_dpi"] = dpi
            state["page_count"] = total_pages
            state["page_range"] = {"start": start_page, "end": end_page}
        state.setdefault("capture_params", {})
        state.setdefault("maxStage", 3)
        save_state_json(cache_dir, state)
    return jsonify({"job_id": job_id})


@app.route("/")
def index():
    return render_template("index.html", app_version=APP_VERSION)


@app.get("/api/version")
def api_version():
    # app 字段给「启动时探测已有实例」用：没它就只能凭端口号猜，容易误认别的服务
    return jsonify({"version": APP_VERSION, "app": "BiliTabCapture", "pid": os.getpid()})


@app.post("/api/quit")
def api_quit():
    """页面上的「退出程序」：先回响应，再让进程真正结束。

    exe 去掉黑框以后用户没有别的出口了（以前靠关控制台窗口），
    不给这个接口就等于每次用完都在后台常驻一个 Flask。
    """
    _log_launch("收到退出请求，进程即将结束")
    threading.Timer(0.6, lambda: os._exit(0)).start()
    return jsonify({"ok": True})


SKIPPED_VERSION_FILE = CACHE_DIR / "skipped_version.txt"


@app.get("/api/skipped_version")
def api_skipped_version():
    value = ""
    try:
        value = SKIPPED_VERSION_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        pass
    return jsonify({"skipped_version": value})


@app.post("/api/skipped_version")
def api_set_skipped_version():
    data = request.get_json(silent=True) or {}
    value = str(data.get("version") or "").strip()
    try:
        ensure_cache_dirs()
        if value:
            SKIPPED_VERSION_FILE.write_text(value, encoding="utf-8")
        else:
            SKIPPED_VERSION_FILE.unlink(missing_ok=True)
    except OSError:
        pass
    return jsonify({"ok": True})


def run_bilibili_download(source_id: str, url: str, cache_dir: Path, bvid: str) -> None:
    """Background Bilibili download started at import time."""
    try:
        # 顺带下音频轨：导出 psz 要拿它当伴奏（制谱用不到，但包里有它才有意义）。
        path = download_bilibili_video(url, cache_dir, with_audio=True)
        # 统一按 BV 命名(保留实际后缀 .mp4/.m4s)，避免标题的非法字符作文件名。
        target = cache_dir / (f"{bvid}" + Path(path).suffix.lower())
        if path.resolve() != target.resolve():
            shutil.move(str(path), str(target))
        path = target
        with STORE_LOCK:
            src = SOURCES.get(source_id)
            if src:
                src["video_path"] = str(path)
                src["download"] = {"status": "done", "message": None}
    except Exception as exc:
        with STORE_LOCK:
            src = SOURCES.get(source_id)
            if src:
                src["download"] = {"status": "error", "message": str(exc)}


def make_cached_job(source_id: str, cache_dir: Path, state: Dict[str, Any]) -> str:
    """Create a done job from persisted cache state; returns the job_id."""
    job_id = uuid.uuid4().hex
    captures = state.get("captures") or []
    with STORE_LOCK:
        JOBS[job_id] = {
            "id": job_id,
            "source_id": source_id,
            "status": "done",
            "phase": "done",
            "logs": ["已从缓存恢复。"],
            "stats": {"captures_kept": len(captures)},
            "captures": captures,
            "metadata": state.get("metadata"),
            "error": None,
            "pdf_url": None,
            "crops_dir": str(cache_dir / "crops"),
            "cache_dir": str(cache_dir),
            "capture_params": state.get("capture_params") or {},
            "created_at": time.time(),
            "updated_at": time.time(),
        }
    return job_id


def restore_images(state: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Reconstruct the frontend images array from persisted state."""
    images = state.get("images")
    if images is not None:
        return images
    return [
        {
            "file": c.get("file"),
            "t": c.get("t", 0),
            "w": c.get("w"),
            "h": c.get("h"),
            "hidden": False,
            "crop": {"l": 0, "r": 1, "t": 0, "b": 1},
            "measures": [],
        }
        for c in (state.get("captures") or [])
    ]


def source_title_from_filename(raw_name: str) -> str:
    """从上传文件的**原始文件名**取出可读标题。

    注意：`secure_filename()` 会剥掉全部非 ASCII 字符（中文名会整个消失，
    "肖邦夜曲.pdf" → "pdf"），因此**标题绝不能从 secure_filename 的结果取**，
    必须用 `upload.filename` 本名，只做最小清理（去扩展名/去目录成分）。
    """
    name = (raw_name or "").replace("\\", "/").split("/")[-1]
    name = name.replace("\x00", "").strip()
    stem = Path(name).stem if name else ""
    return stem.strip() or "未命名"


def safe_upload_name(raw_name: str, suffix: str) -> str:
    """给**落盘**用的安全文件名（ASCII 兜底，避免路径穿越/非法字符）。

    中文名会被剥空，此处回退成 "upload<扩展名>"——文件本身以哈希目录存储，
    磁盘上的名字只用于中转，可读性无关紧要。
    """
    cleaned = secure_filename((raw_name or "").replace("\\", "/").split("/")[-1])
    if not cleaned or cleaned == suffix.lstrip("."):
        return f"upload{suffix}"
    return cleaned


@app.post("/api/import")
def import_source():
    ensure_cache_dirs()
    bvid = (request.form.get("bvid") or "").strip()
    upload = request.files.get("file")

    try:
        if bvid:
            full_url = normalize_bilibili_url(bvid)
            metadata, duration = probe_bilibili_metadata(full_url)
            source_id = uuid.uuid4().hex
            bvid_id, aid = extract_bilibili_id(full_url)
            cache_dir = bilibili_cache_dir(bvid_id or f"av{aid}")
            # 提前写占位 state(含标题等元数据)：即使只下载还没截图，也让历史记录能看到该目录
            ensure_placeholder_state(cache_dir, metadata_to_dict(metadata))
            source = {
                "id": source_id,
                "type": "bilibili",
                "url": full_url,
                "metadata": metadata_to_dict(metadata),
                "duration": duration,
                "cache_dir": str(cache_dir),
                "download": {"status": "idle", "message": None},
            }
            state = load_state_json(cache_dir)
            cached_video = find_video_file(cache_dir)
            has_img = _has_images(cache_dir, state)
            has_par = _has_params(state)
            if has_img or has_par:
                # 有可恢复进度(截图或只存过第2步参数)即命中：交前端弹窗选“恢复/从新开始”。
                source["has_cache"] = True
                source["cache"] = {"cache_dir": str(cache_dir), "type": "bilibili", "key": bvid_id or f"av{aid}", "title": metadata.display_title or metadata.raw_title}
                source["params2"] = read_capture_prefs(state)
                if cached_video is not None:
                    source["download"]["status"] = "done"
                    source["video_path"] = str(cached_video)
                if has_img:
                    job_id = make_cached_job(source_id, cache_dir, state)
                    source["restore"] = {"job_id": job_id, "images": restore_images(state), "layout": state.get("layout"), "maxStage": state.get("maxStage")}
                    source["download"]["status"] = "done"
            elif cached_video is not None:
                source["video_path"] = str(cached_video)
                source["download"]["status"] = "done"
            else:
                source["download"]["status"] = "downloading"
                threading.Thread(
                    target=run_bilibili_download,
                    args=(source_id, full_url, cache_dir, bvid_id or f"av{aid}"),
                    daemon=True,
                ).start()
        elif upload and upload.filename:
            raw_name = upload.filename
            # 标题取原始文件名（保住中文）；落盘名用 ASCII 安全版。
            display_title = source_title_from_filename(raw_name)
            original_name = safe_upload_name(raw_name, Path(raw_name).suffix.lower())
            suffix = Path(original_name).suffix.lower()
            source_id = uuid.uuid4().hex
            upload_dir = UPLOADS_DIR / source_id
            upload_dir.mkdir(parents=True, exist_ok=True)
            saved_path = upload_dir / original_name
            upload.save(saved_path)

            if suffix in ALLOWED_IMAGE_EXTENSIONS:
                metadata = build_video_metadata(raw_title=display_title)
                file_hash = hash_file(saved_path)
                cache_dir = image_cache_dir(file_hash)
                cache_dir.mkdir(parents=True, exist_ok=True)
                crops = cache_dir / "crops"
                crops.mkdir(parents=True, exist_ok=True)

                # 缓存主图（供二次命中时原样恢复）。
                master = cache_dir / f"master{suffix}"
                if not master.exists():
                    with open(master, "wb") as mf:
                        mf.write(saved_path.read_bytes())

                # 首导即把整图作为一张 baseline crop 持久化（单图即态）。
                out_name = "import.png"
                baseline = crops / out_name
                prior = load_state_json(cache_dir)
                hit = has_restorable_cache(cache_dir, prior)
                if not baseline.exists():
                    _im = Image.open(str(master)).convert("RGB")
                    _im.save(baseline)
                    _w, _h = _im.size
                    _caps = [{"file": out_name, "url": "x", "t": 0.0, "w": _w, "h": _h}]
                    save_state_json(
                        cache_dir,
                        {
                            "captures": _caps,
                            "images": restore_images({"captures": _caps}),
                            "capture_params": {},
                            "metadata": metadata_to_dict(metadata),
                        },
                    )

                source = {
                    "id": source_id,
                    "type": "image",
                    "path": str(master),
                    "metadata": metadata_to_dict(metadata),
                    "duration": None,
                    "cache_dir": str(cache_dir),
                    "download": {"status": "done", "message": None},
                }

                # 有可恢复截图才真正命中显示（再次导入同一张图时的情形）。
                if hit:
                    state = load_state_json(cache_dir)
                    job_id = make_cached_job(source_id, cache_dir, state)
                    source["restore"] = {
                        "job_id": job_id,
                        "images": restore_images(state),
                        "layout": state.get("layout"),
                        "maxStage": state.get("maxStage"),
                    }
                    source["has_cache"] = True
                    source["cache"] = {"cache_dir": str(cache_dir), "type": "image", "key": file_hash,
                                       "title": metadata.display_title or metadata.raw_title}
            elif suffix in ALLOWED_PDF_EXTENSIONS:
                file_hash = hash_file(saved_path)
                metadata = build_video_metadata(raw_title=display_title)
                cache_dir = pdf_cache_dir(file_hash)
                cache_dir.mkdir(parents=True, exist_ok=True)
                master = cache_dir / "master.pdf"
                if not master.exists():
                    shutil.move(str(saved_path), str(master))
                else:
                    saved_path.unlink(missing_ok=True)

                dpi = read_capture_dpi((load_state_json(cache_dir) or {}).get("pdf_dpi"))
                page_count = pdf_render.pdf_page_count(master)
                source = {
                    "id": source_id,
                    "type": "pdf",
                    "path": str(master),
                    "metadata": metadata_to_dict(metadata),
                    "duration": None,
                    "page_count": page_count,
                    "dpi": dpi,
                    "pdf_dpi": dpi,
                    "cache_dir": str(cache_dir),
                    "download": {"status": "done", "message": None},
                }
                state = load_state_json(cache_dir)
                has_img = _has_images(cache_dir, state)
                has_par = _has_params(state)
                if has_img or has_par:
                    source["has_cache"] = True
                    source["cache"] = {"cache_dir": str(cache_dir), "type": "pdf", "key": file_hash,
                                       "title": metadata.display_title or metadata.raw_title}
                    source["params2"] = read_capture_prefs(state)
                    if has_img:
                        job_id = make_cached_job(source_id, cache_dir, state)
                        source["restore"] = {"job_id": job_id, "images": restore_images(state),
                                             "layout": state.get("layout"), "maxStage": state.get("maxStage")}
            elif suffix in ALLOWED_VIDEO_EXTENSIONS:
                duration = get_video_duration(saved_path)
                metadata = build_video_metadata(raw_title=display_title)
                file_hash = hash_file(saved_path)
                cache_dir = local_cache_dir(file_hash)
                cache_dir.mkdir(parents=True, exist_ok=True)
                # 提前占位 state：导入本地视频即写（即使未截图，历史也可见标题）
                ensure_placeholder_state(cache_dir, metadata_to_dict(metadata))
                cached_video = cache_dir / f"video{suffix}"
                if cached_video.exists():
                    saved_path.unlink(missing_ok=True)
                else:
                    shutil.move(str(saved_path), str(cached_video))
                source = {
                    "id": source_id,
                    "type": "local",
                    "path": str(cached_video),
                    "metadata": metadata_to_dict(metadata),
                    "duration": duration,
                    "cache_dir": str(cache_dir),
                    "download": {"status": "done", "message": None},
                    "video_path": str(cached_video),
                }
                state = load_state_json(cache_dir)
                has_img = _has_images(cache_dir, state)
                has_par = _has_params(state)
                if has_img or has_par:
                    source["has_cache"] = True
                    source["cache"] = {"cache_dir": str(cache_dir), "type": "local", "key": file_hash,
                                       "title": metadata.display_title or metadata.raw_title}
                    source["params2"] = read_capture_prefs(state)
                    if has_img:
                        job_id = make_cached_job(source_id, cache_dir, state)
                        source["restore"] = {"job_id": job_id, "images": restore_images(state), "layout": state.get("layout"), "maxStage": state.get("maxStage")}
            else:
                return json_error("不支持的文件格式，请使用视频（mp4/mov/mkv/webm/m4s）、图片（png/jpg/webp/bmp/gif）或 PDF。")
        else:
            return json_error("请填写 BV 号，或选择本地视频。")

        # 文件导入后内容均已进入持久缓存(bv/local/img)：清理 uploads 里的上传中转。
        # 图片已复制到 img/<hash>/master、视频已 move 到 local/<hash>/；
        # 该 uploads/<source_id> 只是过渡，可一并删除，避免目录越攒越多。
        if "upload_dir" in locals() and upload_dir is not None and upload_dir.exists():
            shutil.rmtree(upload_dir, ignore_errors=True)

        with STORE_LOCK:
            SOURCES[source_id] = source

        return jsonify(source)
    except ValueError as exc:
        return json_error(str(exc), 400)
    except Exception as exc:
        return json_error(str(exc), 500)


@app.get("/api/source/<source_id>/download")
def source_download_status(source_id: str):
    with STORE_LOCK:
        source = SOURCES.get(source_id)
    if source is None:
        return json_error("未知的视频源。", 404)
    return jsonify(source.get("download") or {"status": "idle", "message": None})


@app.post("/api/cache_clear")
def cache_clear():
    """按导入类型清除该源的缓存（截图/裁剪进度；可选整目录删除）。

    参数：type ∈ {bilibili, local, image}；key = bvid | 哈希；
        full=true -> 整缓存目录全部删除（“从新开始”），
        否则只清 crops+state(仍保留下载好的视频等)。
    仅允许删除 CACHE/bv、/local、/img 下的已知目录。
    """
    payload = request.get_json(force=True, silent=True) or {}
    kind = payload.get("type")
    key = (payload.get("key") or "").strip()
    full = bool(payload.get("full"))
    safe_key = Path(key).name if key else ""
    if not safe_key or safe_key != key.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]:
        return json_error("非法 key。", 400)

    if kind == "bilibili":
        cache_dir = bilibili_cache_dir(safe_key)
    elif kind in _CACHE_DIR_BY_KIND:
        cache_dir = _CACHE_DIR_BY_KIND[kind](safe_key)
    else:
        return json_error("未知缓存类型。", 400)

    if not _cache_clearable(cache_dir):
        return json_error("不允许清除该目录。", 403)

    if full:
        import shutil as _sh
        _sh.rmtree(cache_dir, ignore_errors=True)
        cache_dir.mkdir(parents=True, exist_ok=True)   # 保留空目录让后续照常写入
        return jsonify({"ok": True})

    for old in (cache_dir / "crops").glob("*.png"):
        old.unlink(missing_ok=True)
    # PDF：渲染图也要一并清掉，否则“从新开始”后仍会命中旧 DPI 的渲染缓存。
    for old in (cache_dir / "pages").glob("*.png"):
        old.unlink(missing_ok=True)
    for old in (cache_dir / "pages").glob(".dpi*.txt"):
        old.unlink(missing_ok=True)
    (cache_dir / "state.json").unlink(missing_ok=True)
    # 注意：不清除 SOURCES/JOBS 里的内存 source——用户“从新开始”后仍要沿用同一个
    # source 继续处理当前文件，只是不再命中旧缓存。
    return jsonify({"ok": True})


# --------------------------------------------------------------------------
# 历史记录（bv/img/local 持久缓存里可恢复的条目）
# --------------------------------------------------------------------------
_CACHE_KIND_DIR = {
    "bilibili": "bv",
    "image": "img",
    "local": "local",
    "pdf": "pdf",
}
_CACHE_DIR_BY_KIND = {
    "bilibili": bilibili_cache_dir,
    "image": image_cache_dir,
    "local": local_cache_dir,
    "pdf": pdf_cache_dir,
}
# PDF 源在“卡片/截图”层面完全复用图片的那套逻辑（裁剪、去色、分页排版），
# 因此除缓存目录与渲染方式不同外，其余分支都与 image 合并处理。
IMAGE_LIKE_TYPES = {"image", "pdf"}
_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]")


def _pick_cover_image(cache_dir: Path, state: Optional[Dict] = None) -> Optional[Path]:
    """挑选用于列表封面的本地 PNG：优先 state.images[0].file 所在 crops，否则 crops 里第一张。"""
    if state is None:
        state = load_state_json(cache_dir)
    crops = cache_dir / "crops"
    name = None
    if state:
        first_img = (state.get("images") or [{}])[0]
        name = first_img.get("file")
        if not name:
            first_cap = (state.get("captures") or [{}])[0]
            name = first_cap.get("file")
    if name:
        p = crops / name
        if p.exists():
            return p
    st = sorted(crops.glob("*.png"), key=lambda q: q.stat().st_ctime if q.exists() else 0)
    st += sorted(crops.glob("import.png"), key=lambda q: 0)  # import already covered
    for cand in sorted(crops.glob("*.png"), key=lambda q: q.name):
        if cand.exists():
            return cand
    return None


def _dir_size(p: "Path") -> int:
    total = 0
    try:
        for f in p.rglob("*"):
            if f.is_file():
                total += f.stat().st_size
    except OSError:
        pass
    return total


# 第 2 步截图参数默认(旧版缓存无这些时也应回退)  —— 前向兼容
PARAMS2_DEFAULTS = {
    "startSeconds": 0.0,
    "endSeconds": None,
    "sample_every": 2.0,
    "diff_threshold": 0.01,
    "band_half_width": 90,
    "compare_window": 1,
    "keep_all": False,
    "tolerance": 300.0,
    "softness": 90.0,
    "coeff_horizontal": 0.7,
    "coeff_vertical": 0.8,
    "stitch_max_width": 600,
    # 抽帧前裁切(第2步裁剪框)归一化比率
    "cropStart": 0.0,
    "cropEnd": 1.0,
    "cropLeft": 0.0,
    "cropRight": 1.0,
    # PDF 逐页渲染分辨率（仅 PDF 源使用；默认 200，可在第 2 步修改）
    "pdf_dpi": PDF_DPI_DEFAULT,
    # PDF 页码区间（1 基闭区间；仅 PDF 源使用）
    "startPage": 1,
    "endPage": None,
}


def read_capture_prefs(state: Optional[dict]) -> dict:
    """把 state.params2 与该类型参数默认合并，缺失字段回退默认(兼容旧版)."""
    prefs = dict(PARAMS2_DEFAULTS)
    if state and isinstance(state.get("params2"), dict):
        for k, v in state["params2"].items():
            if k in prefs and v is not None:
                prefs[k] = v
    return prefs


def ensure_placeholder_state(cache_dir: Path, metadata: Dict[str, Any], params: Optional[dict] = None) -> bool:
    """若该 cache 目录还没有 state，写占位 state 并(可选)埋伏 params2(第2步可恢复)."""
    pfile = cache_dir / "state.json"
    if pfile.exists():
        return False
    save_state_json(
        cache_dir,
        {
            "captures": [],
            "images": [],
            "capture_params": {},
            "metadata": metadata,
            "layout": None,
            "maxStage": None,
            **({"params2": params} if params else {}),
        },
    )
    return True


def _entry_title(state: Optional[Dict]) -> str:
    if not state:
        return ""
    md = state.get("metadata") or {}
    return md.get("display_title") or md.get("raw_title") or ""


def _history_entries():
    """遍历 bv/img/local 中所有子目录，每条一律作为一条历史。

    该功能用于“管理本地存储占用”，因此不能像按 state.json 存在与否来筛——
    即使只下载好视频、还没走到截图/写 state，也应列出（那常是最占空间的）。
    """
    out = []
    for kind, sub in _CACHE_KIND_DIR.items():
        base = CACHE_DIR / sub
        if not base.exists():
            continue
        for cd in sorted(base.iterdir()):
            if not cd.is_dir():
                continue
            key = cd.name
            state = load_state_json(cd)  # 可能为空
            meta = (state or {}).get("metadata") or {}
            title = _entry_title(state) or key
            chnl = meta.get("channel") or ""
            kind_label = {"bilibili": "B站视频", "image": "图片", "local": "本地视频", "pdf": "PDF"}.get(kind, kind)
            mg = (state or {}).get("maxStage") if state else None

            def _playable(directory: Path, exts=(".mp4", ".mkv", ".webm", ".mov", ".m4s", ".m4s")):
                for p in directory.iterdir():
                    if p.is_file() and p.name.lower().endswith(exts):
                        return p
                return None

            resumable = False
            if kind in ("local", "bilibili"):
                # 能提供可播放文件即可继续(无论是否有截图 state)
                resumable = bool(_playable(cd)) or bool(state and state.get("captures"))
            elif kind == "image":
                master = next((p for p in cd.iterdir()
                               if p.is_file() and p.name.lower().startswith("master")), None)
                resumable = bool(master) or bool(state and state.get("captures"))
            elif kind == "pdf":
                # PDF：master.pdf 在就能重新渲染 → 可恢复；渲染图缺失时重导会重渲。
                master = (cd / "master.pdf")
                resumable = master.exists() or bool(state and state.get("captures"))
            out.append({
                "kind": kind,          # bilibili|image|local
                "label": kind_label,
                "key": key,            # bvid/hash
                "title": title,
                "channel": chnl,
                "mtime": float(cd.stat().st_mtime) if cd.exists() else 0.0,
                "size": _dir_size(cd),
                "resumable": resumable,
                "stage": mg or 0,
            })
    out.sort(key=lambda e: e["mtime"], reverse=True)
    return out


@app.get("/api/history")
def api_history():
    return jsonify({"entries": _history_entries()})


import time as _time  # noqa

_BILI_COVER_CACHE = {}      # bvid -> (ts, bytes)
_BILI_COVER_TTL = 600      # 秒


def _bilibili_real_cover(key: str) -> Optional[bytes]:
    """拉取 B 站视频真实封面(pic)到内存(短 TTL)。失败返回 None。"""
    import time as _t
    now = _t.time()
    cached = _BILI_COVER_CACHE.get(key)
    if cached and now - cached[0] < _BILI_COVER_TTL:
        return cached[1]
    try:
        import bili as _bili
        url = "https://api.bilibili.com/x/web-interface/view?bvid=" + key
        r = _bili._session.get(url, timeout=8)
        r.raise_for_status()
        pic = (r.json().get("data") or {}).get("pic")
        if not pic:
            return None
        pr = _bili._session.get(pic, timeout=8,
                                headers={"Referer": "https://www.bilibili.com/"})
        pr.raise_for_status()
        content = pr.content
        if content:
            _BILI_COVER_CACHE[key] = (now, content)
            if len(_BILI_COVER_CACHE) > 200:
                _BILI_COVER_CACHE.clear()
            return content
    except Exception:
        pass
    return None


@app.get("/api/history/cover")
def api_history_cover():
    kind = request.args.get("kind") or ""
    key = request.args.get("key") or ""
    safe_key = Path(key).name if key else ""
    if kind not in _CACHE_DIR_BY_KIND or not safe_key:
        return json_error("参数错误。", 400)
    cache_dir = _CACHE_DIR_BY_KIND[kind](safe_key)
    if not _cache_clearable(cache_dir):
        return json_error("不允许访问该目录。", 403)

    # B 站用真实封面(pic)优先；失败或非 bilibili 退回本地首帧。
    if kind == "bilibili":
        real = _bilibili_real_cover(safe_key)
        if real:
            from flask import Response
            return Response(real, mimetype="image/jpeg")

    cover = _pick_cover_image(cache_dir)
    if not cover:
        return json_error("没有封面。", 404)
    return send_file(str(cover), mimetype="image/png")


@app.post("/api/history/delete")
def api_history_delete():
    """多选/全选删除：删除选中的 cache 目录(bv/img/local 之一)。"""
    payload = request.get_json(force=True, silent=True) or {}
    items = payload.get("items") or []
    removed = 0
    for it in items:
        kind = (it or {}).get("kind")
        key = (it or {}).get("key") or ""
        safe_key = Path(key).name if isinstance(key, str) else ""
        if kind not in _CACHE_DIR_BY_KIND or not safe_key:
            continue
        cache_dir = _CACHE_DIR_BY_KIND[kind](safe_key)
        if not _cache_clearable(cache_dir):
            continue
        try:
            import shutil as _sh
            with STORE_LOCK:
                for sid, src in list(SOURCES.items()):
                    if Path(str(src.get("cache_dir") or "")).resolve() == cache_dir.resolve():
                        SOURCES.pop(sid, None)
                for jid, job in list(JOBS.items()):
                    if Path(str(job.get("cache_dir") or "")).resolve() == cache_dir.resolve():
                        JOBS.pop(jid, None)
            _sh.rmtree(cache_dir, ignore_errors=True)
            removed += 1
        except OSError:
            continue
    return jsonify({"removed": removed})


@app.post("/api/history/restore")
def api_history_restore():
    """按 cache 类型/键重建 source 返回。

    有 state(可恢复截图/裁剪) 时带 .restore；否则(如只下载好视频还没截图)只返回
    基础 source(前端当作“继续/新开始”处理，走到截图步骤)。此功能管理本地占用，
    故“无截图但有原文件”也能打开继续。
    """
    payload = request.get_json(force=True, silent=True) or {}
    kind = payload.get("kind") or ""
    key = (payload.get("key") or "").strip()
    safe_key = Path(key).name if key else ""
    if kind not in _CACHE_DIR_BY_KIND or not safe_key:
        return json_error("参数错误。", 400)
    cache_dir = _CACHE_DIR_BY_KIND[kind](safe_key)
    if not _cache_clearable(cache_dir):
        return json_error("不允许访问该目录。", 403)

    state = load_state_json(cache_dir)
    has_images = bool(state and (state.get("captures") or state.get("images")))
    meta = (state or {}).get("metadata") or {}

    source_id = uuid.uuid4().hex
    if kind == "bilibili":
        fid = next((p for p in cache_dir.iterdir()
                    if p.is_file() and p.name.lower().endswith((".mp4", ".mkv", ".webm", ".mov", ".m4s"))), None)
        try:
            dl = get_video_duration(fid) if fid is not None else None
        except Exception:
            dl = None
        source = {
            "id": source_id, "type": "bilibili",
            "url": meta.get("source_url") or f"https://www.bilibili.com/video/{safe_key}",
            "metadata": meta,
            "duration": dl,
            "cache_dir": str(cache_dir),
            "download": {"status": "done", "message": None},
        }
        if fid:
            source["video_path"] = str(fid)
    elif kind in ("image", "pdf"):
        master = next((p for p in cache_dir.iterdir()
                       if p.is_file() and p.name.lower().startswith("master")), None)
        if kind == "pdf":
            if master is None:
                return json_error("PDF 原文件缺失。", 404)
            state = load_state_json(cache_dir) or {}
            source = {
                "id": source_id, "type": "pdf",
                "path": str(master),
                "metadata": meta, "duration": None,
                "page_count": state.get("page_count"),
                "dpi": read_capture_dpi(state.get("pdf_dpi")),
                "pdf_dpi": read_capture_dpi(state.get("pdf_dpi")),
                "cache_dir": str(cache_dir),
                "download": {"status": "done", "message": None},
            }
        else:
            source = {
                "id": source_id, "type": "image",
                "path": str(master) if master else (next((p for p in cache_dir.iterdir()
                                                          if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg")), None)),
                "metadata": meta, "duration": None,
                "cache_dir": str(cache_dir),
                "download": {"status": "done", "message": None},
            }
            if not source["path"]:
                return json_error("图片原文件缺失。", 404)
            if not has_images:
                # 无截图态：走 /start_image_capture 前前端会直接读原图
                has_images = False
    else:  # local
        vid = next((p for p in cache_dir.iterdir()
                    if p.is_file() and p.name.lower().endswith((".mp4", ".mkv", ".webm", ".mov", ".m4s"))), None)
        if not vid:
            return json_error("本地视频文件缺失。", 404)
        try:
            dl = get_video_duration(vid)
        except Exception:
            dl = None
        source = {
            "id": source_id, "type": "local", "path": str(vid),
            "metadata": meta, "duration": dl, "cache_dir": str(cache_dir),
            "download": {"status": "done", "message": None}, "video_path": str(vid),
        }

    if has_images:
        job_id = make_cached_job(source_id, cache_dir, state)
        source["restore"] = {
            "job_id": job_id,
            "images": restore_images(state),
            "layout": (state or {}).get("layout"),
            "maxStage": (state or {}).get("maxStage"),
        }
    # 截图参数(第2步)一并带出（含占位/旧版无则回退默认）
    source["params2"] = read_capture_prefs(state)
    with STORE_LOCK:
        SOURCES[source_id] = source
    return jsonify(source)


@app.post("/api/save_capture_prefs")
def api_save_capture_prefs():
    """第 2 步(截图)参数变动即存——无需已生成截图，让“截图前”也能恢复进度。"""
    payload = request.get_json(force=True, silent=True) or {}
    source_id = payload.get("source_id")
    if not source_id:
        return json_error("缺少 source_id。", 400)
    with STORE_LOCK:
        src = SOURCES.get(source_id)
    if not src:
        return json_error("未知的视频源。", 404)
    cache_dir_str = src.get("cache_dir")
    if not cache_dir_str:
        return json_error("该源无缓存目录。", 409)
    cache_dir = Path(cache_dir_str)

    allowed = set(PARAMS2_DEFAULTS.keys())
    params = (payload.get("params") or {})
    clean = {k: v for k, v in params.items() if k in allowed}
    state = load_state_json(cache_dir) or {
        "captures": [], "images": [], "capture_params": {},
        "metadata": src.get("metadata") or {},
    }
    state["params2"] = clean
    # PDF 的 DPI 也单独存一份：导入/恢复时无需解 params2 就能拿到渲染分辨率。
    if "pdf_dpi" in clean:
        state["pdf_dpi"] = read_capture_dpi(clean["pdf_dpi"])
        src["pdf_dpi"] = state["pdf_dpi"]
    if "maxStage" not in state or state.get("maxStage") in (None, 0):
        state["maxStage"] = 2
    save_state_json(cache_dir, state)
    return jsonify({"ok": True})


@app.post("/api/save_state")
def save_state():
    """Persist the frontend adjustment state (images) into the job's cache dir."""
    payload = request.get_json(force=True, silent=True) or {}
    try:
        job_id = payload.get("job_id")
        with STORE_LOCK:
            job = JOBS.get(job_id)
        if job is None:
            return json_error("未知的任务。", 404)
        cache_dir_str = job.get("cache_dir")
        if not cache_dir_str:
            return json_error("该任务没有缓存目录。", 409)
        cache_dir = Path(cache_dir_str)
        state = load_state_json(cache_dir) or {}
        state.setdefault("images", [])
        if payload.get("images") is not None:
            # 完整列表（结构性变更：分割/合并/插入/排序/删除等）。
            state["images"] = payload["images"]
        elif payload.get("image") is not None:
            # 单张图片的增量补丁（裁剪/小节线/隐藏）。
            patch = payload["image"]
            target = next((img for img in state["images"] if img.get("file") == patch.get("file")), None)
            if target is None:
                state["images"].append(patch)
            else:
                if "crop" in patch:
                    target["crop"] = patch["crop"]
                if "measures" in patch:
                    target["measures"] = patch["measures"]
                if "hidden" in patch:
                    target["hidden"] = patch["hidden"]
        if payload.get("layout") is not None:
            state["layout"] = payload["layout"]
        if payload.get("maxStage") is not None:
            state["maxStage"] = payload["maxStage"]
        save_state_json(cache_dir, state)
        return jsonify({"ok": True})
    except Exception as exc:
        return json_error(str(exc), 500)


@app.post("/api/bilibili/login")
def bilibili_login_start():
    global BILIBILI_LOGIN_TOKEN

    with BILIBILI_LOGIN_LOCK:
        if BILIBILI_LOGIN["status"] == "running":
            return jsonify(dict(BILIBILI_LOGIN))

    token = uuid.uuid4().hex
    with BILIBILI_LOGIN_LOCK:
        BILIBILI_LOGIN_TOKEN = token
        BILIBILI_LOGIN.update(status="running", qr=None, message=None)

    threading.Thread(target=run_bilibili_login_worker, args=(token,), daemon=True).start()

    with BILIBILI_LOGIN_LOCK:
        return jsonify(dict(BILIBILI_LOGIN))


@app.get("/api/bilibili/login")
def bilibili_login_status():
    with BILIBILI_LOGIN_LOCK:
        snapshot = dict(BILIBILI_LOGIN)
    # cookie.txt is the source of truth for "logged in", not the in-memory
    # process status (which can stay "success" after the cookie is removed).
    if bilibili_cookie_path().exists():
        snapshot.update(status="success", qr=None, message="已登录。")
    elif snapshot["status"] == "success":
        snapshot.update(status="idle", qr=None, message=None)
    return jsonify(snapshot)


@app.post("/api/bilibili/logout")
def bilibili_logout():
    global BILIBILI_LOGIN_TOKEN

    with BILIBILI_LOGIN_LOCK:
        BILIBILI_LOGIN_TOKEN = None
        BILIBILI_LOGIN.update(status="idle", qr=None, message=None)

    cookie_path = bilibili_cookie_path()
    if cookie_path.exists():
        cookie_path.unlink()

    return jsonify({"status": "idle", "qr": None, "message": None})


@app.post("/api/preview")
def preview_source():
    ensure_cache_dirs()
    data = request.get_json(force=True, silent=True) or {}
    try:
        source = source_or_error(data.get("source_id"))
        time_sec = parse_float(data.get("time"), "time", 0.0)
        if time_sec < 0:
            raise ValueError("时间必须大于等于 0")

        # PDF 源：time 是页号（1 基），预览 = 该页渲染图缩成 jpg（与视频预览同一套返回结构）。
        if source["type"] == "pdf":
            page_no = max(1, int(round(time_sec)) or 1)
            dpi = read_capture_dpi(data.get("dpi") if data.get("dpi") else source.get("pdf_dpi"))
            total = pdf_render.pdf_page_count(Path(source["path"]))
            page_no = min(page_no, total)
            preview_name = f"{source['id']}_p{page_no}_{uuid.uuid4().hex[:8]}.jpg"
            preview_path = PREVIEWS_DIR / preview_name
            image = pdf_render.render_pdf_page(Path(source["path"]), page_no - 1, dpi)
            if image.width > 1400:
                ratio = 1400 / image.width
                image = image.resize((1400, max(1, int(image.height * ratio))), RESAMPLE)
            image.convert("RGB").save(preview_path, quality=88)
            image.close()
            return jsonify({
                "preview_url": f"/api/previews/{preview_name}",
                "duration": None,
                "quality": None,
                "page": page_no,
                "page_count": total,
            })

        preview_name = f"{source['id']}_{int(time_sec * 1000)}_{uuid.uuid4().hex[:8]}.jpg"
        preview_path = PREVIEWS_DIR / preview_name

        resp_quality = None
        if source["type"] == "bilibili":
            cached = Path(source.get("video_path") or "")
            base_dir = Path(source.get("cache_dir")) if source.get("cache_dir") else cached.parent
            if cached.exists():
                video_path = cached
            else:
                # 预览也用“最终下载的同一清晰度”：缓存目录下载整份（非 low 预览副本）
                video_path = download_bilibili_video(source["url"], base_dir, with_audio=True)
                source["video_path"] = str(video_path)
            save_video_frame(video_path, preview_path, time_sec=time_sec)
            # 诚实清晰度：优先 .dlqh(实测像素高度)；否则退 .dlqn(请求档位)
            dlh = base_dir / ".dlqh.txt"
            if dlh.exists():
                try:
                    hv = dlh.read_text(encoding="utf-8").strip()
                    if hv:
                        resp_quality = "px:" + hv
                except OSError:
                    pass
            if not resp_quality:
                dl = base_dir / ".dlqn.txt"
                if dl.exists():
                    try:
                        qv = dl.read_text(encoding="utf-8").strip()
                        if qv:
                            resp_quality = "q:" + qv
                    except OSError:
                        pass
        else:
            save_video_frame(Path(source["path"]), preview_path, time_sec=time_sec)

        return jsonify(
            {
                "preview_url": f"/api/previews/{preview_name}",
                "duration": source.get("duration"),
                "quality": resp_quality,
            }
        )
    except Exception as exc:
        return json_error(str(exc), 500)


@app.post("/api/probe")
def probe_start():
    """导入体检：自动识别谱条位置 / 翻页还是滚动 / 推荐采样参数。

    体检要解码十几帧并做谱线分析，1080p 源可能十几秒，所以丢后台线程，
    前端轮询 GET /api/probe 取结果（避免请求超时、也不卡住其它接口）。
    """
    ensure_cache_dirs()
    payload = request.get_json(force=True, silent=True) or {}
    try:
        source = source_or_error(payload.get("source_id"))
        if source["type"] in IMAGE_LIKE_TYPES:
            return json_error("只有视频源可以自动检测（图片/PDF 请直接手动裁剪）。")
        start_sec = parse_float(payload.get("start"), "start", 0.0)
        end_sec = parse_optional_float(payload.get("end"), "end")
        # 用户手动框好的谱区（可选）：传了就只在该框内推荐参数、不改框。
        crop = payload.get("crop") or None
        if crop is not None:
            crop = {
                "x_start": parse_float(crop.get("x_start"), "crop.x_start", 0.0),
                "y_start": parse_float(crop.get("y_start"), "crop.y_start", 0.0),
                "x_end": parse_float(crop.get("x_end"), "crop.x_end", 1.0),
                "y_end": parse_float(crop.get("y_end"), "crop.y_end", 1.0),
            }
            validate_crop_ratios(crop["y_start"], crop["y_end"])
            validate_crop_x_ratios(crop["x_start"], crop["x_end"])
        with PROBE_LOCK:
            if PROBE_STATE["state"] == "running":
                return jsonify(dict(PROBE_STATE))
            PROBE_STATE.update(state="running", result=None, error=None,
                               started=time.time(), source_id=source["id"])
        t = threading.Thread(target=run_probe_job,
                             args=(source["id"], start_sec, end_sec, crop), daemon=True)
        t.start()
        return jsonify({"state": "running"})
    except Exception as exc:
        return json_error(str(exc), 500)


@app.get("/api/probe")
def probe_status():
    with PROBE_LOCK:
        data = dict(PROBE_STATE)
    data["elapsed"] = round(time.time() - data["started"], 1) if data.get("started") else 0
    return jsonify(data)


@app.post("/api/captures")
def start_captures():
    ensure_cache_dirs()
    payload = request.get_json(force=True, silent=True) or {}
    try:
        source = source_or_error(payload.get("source_id"))
        # 滚动谱轻量 job：只建一个 job_id 给滚动引擎存 PDF / 接进度，不跑截图线程。
        # （滚动谱不需要先截图，引擎会自己逐帧处理视频。）
        if parse_bool(payload.get("scroll_only")):
            if source["type"] in IMAGE_LIKE_TYPES:
                return json_error("滚动谱只支持视频。")
            job_id = uuid.uuid4().hex
            evict_superseded_jobs(source["id"], keep_job_id=job_id)
            cleanup_source_transient(source["id"])
            with STORE_LOCK:
                JOBS[job_id] = {
                    "id": job_id,
                    "source_id": payload.get("source_id"),
                    "status": "done",
                    "phase": "scroll",
                    "logs": [],
                    "stats": {"captures_kept": 0},
                    "captures": [],
                    "metadata": None,
                    "error": None,
                    "pdf_url": None,
                    "scroll_only": True,
                    "created_at": time.time(),
                    "updated_at": time.time(),
                }
            return jsonify({"job_id": job_id, "scroll_only": True})
        if source["type"] in IMAGE_LIKE_TYPES:
            return start_image_capture(source, payload)
        start_sec = parse_float(payload.get("start"), "start", 0.0)
        end_sec = parse_optional_float(payload.get("end"), "end")
        if start_sec < 0:
            return json_error("开始时间必须大于等于 0。")
        if end_sec is not None and end_sec <= start_sec:
            return json_error("结束时间必须大于开始时间。")
        validate_crop_ratios(
            parse_float(payload.get("crop_y_start"), "crop_y_start", 0.0),
            parse_float(payload.get("crop_y_end"), "crop_y_end", 1),
        )

        job_id = uuid.uuid4().hex
        # 重新生成为同一 source，取代旧同源已完成 job（进行中的保留），清掉旧 preview。
        evict_superseded_jobs(source["id"], keep_job_id=job_id)
        cleanup_source_transient(source["id"])
        with STORE_LOCK:
            JOBS[job_id] = {
                "id": job_id,
                "source_id": payload.get("source_id"),
                "status": "queued",
                "phase": "queued",
                "logs": [],
                "stats": None,
                "captures": [],
                "metadata": None,
                "error": None,
                "pdf_url": None,
                "created_at": time.time(),
                "updated_at": time.time(),
            }

        thread = threading.Thread(
            target=run_capture_job,
            args=(job_id, payload),
            daemon=True,
        )
        thread.start()
        return jsonify({"job_id": job_id})
    except Exception as exc:
        return json_error(str(exc))


@app.get("/api/captures/<job_id>/<path:filename>")
def capture_file(job_id: str, filename: str):
    return send_from_directory(job_crops_dir(job_id), filename, as_attachment=False)


@app.get("/api/capture_preview/<job_id>/<path:filename>")
def capture_preview(job_id: str, filename: str):
    """按当前去色/反色/配色设置实时返回处理后的单张截图。

    流程：原图 → (可选)按音符颜色二值化 → (可选)染色为文字/背景色 → (可选)反色。
    """
    crops_dir = job_crops_dir(job_id)
    src = crops_dir / filename
    if not src.exists():
        return json_error("未知的截图。", 404)

    invert = parse_bool(request.args.get("invert"))
    binarize = parse_bool(request.args.get("binarize"))

    note_rgb = parse_optional_note_color(request.args.get("note_color"))
    tolerance = parse_float(request.args.get("tolerance"), "tolerance", 300.0)
    softness = parse_float(request.args.get("softness"), "softness", 90.0)

    try:
        img = Image.open(src).convert("RGB")
        if binarize and note_rgb is not None:
            img = extract_note_mask(img, note_rgb, tolerance, softness).convert("RGB")
        if invert:
            img = ImageOps.invert(img)
        buf = io.BytesIO()
        img.save(buf, "PNG")
        buf.seek(0)
        return send_file(buf, mimetype="image/png")
    except Exception as exc:
        return json_error(str(exc), 500)


def _parse_layout_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    margin = int(parse_float(payload.get("margin"), "margin", 40))
    spacing = int(parse_float(payload.get("spacing"), "spacing", 25))
    title_spacing = int(parse_float(payload.get("title_spacing"), "title_spacing", 130))
    scale = parse_float(payload.get("scale"), "scale", 1.0)
    scale = max(0.05, min(10.0, scale))
    bg_color = (payload.get("bg_color") or "white").strip()
    if not re.fullmatch(r"#[0-9a-fA-F]{6}|[a-zA-Z]+", bg_color):
        bg_color = "white"
    text_color = parse_hex_color(payload.get("text_color"), "#181818")
    binarize = parse_bool(payload.get("binarize"))
    invert = parse_bool(payload.get("invert"))
    note_rgb = parse_optional_note_color(payload.get("note_color"))
    tolerance = parse_float(payload.get("tolerance"), "tolerance", 300.0)
    softness = parse_float(payload.get("softness"), "softness", 90.0)
    orientation = payload.get("orientation") or "portrait"
    if orientation not in ("portrait", "landscape"):
        orientation = "portrait"
    align = payload.get("align") or "left"
    if align not in ("left", "center", "right"):
        align = "left"
    valign = payload.get("valign") or "top"
    if valign not in ("top", "center", "bottom"):
        valign = "top"
    # 每行小节数：0 = 自动（按中位条宽与 scale 反推）。上限 12，再多会挤成一条线。
    per_row = int(parse_float(payload.get("per_row"), "per_row", 0))
    per_row = max(0, min(12, per_row))
    # 小节级去重：默认开。关掉就完全回到旧行为。
    #
    # 「非谱画面过滤」默认**关**：裁剪区域由用户自己在第 2 步框定，
    # 框对了本来就不会有实拍画面；而这个判据一旦误判就会把正常内容整批删掉
    # （实测暗底谱面就因为判据不匹配被判成非谱、11 张截图全丢）。留作手动开关。
    def _bool_or(value: Any, default: bool) -> bool:
        if value is None or value == "":
            return default
        return parse_bool(value)

    dedupe_measures = _bool_or(payload.get("dedupe_measures"), True)
    drop_non_tab = _bool_or(payload.get("drop_non_tab"), False)
    # 去重力度：loose / balanced / strict；auto = 按这批切片自动推荐
    dedupe_tier = (payload.get("dedupe_tier") or "auto").strip().lower()
    if dedupe_tier not in ("auto", "loose", "balanced", "strict"):
        dedupe_tier = "auto"
    # 滚动谱是否用小节号当主键：auto / on / off
    # （有的滚动谱没有小节号，所以默认 auto：探测到就用，探测不到自动回退）
    bar_no_mode = (payload.get("bar_no_mode") or "auto").strip().lower()
    if bar_no_mode not in ("auto", "on", "off"):
        bar_no_mode = "auto"
    title = (payload.get("title") or "").strip()
    title_lines = [ln for ln in title.splitlines() if ln.strip()]
    return {
        "margin": margin,
        "spacing": spacing,
        "title_spacing": title_spacing,
        "scale": scale,
        "bg_color": bg_color,
        "text_color": text_color,
        "binarize": binarize,
        "invert": invert,
        "note_rgb": note_rgb,
        "tolerance": tolerance,
        "softness": softness,
        "orientation": orientation,
        "align": align,
        "valign": valign,
        "per_row": per_row,
        "title_lines": title_lines,
        "dedupe_measures": dedupe_measures,
        "drop_non_tab": drop_non_tab,
        "dedupe_tier": dedupe_tier,
        "bar_no_mode": bar_no_mode,
    }


def prepare_final_strips(
    job_id: str, payload: Dict[str, Any], opts: Dict[str, Any]
) -> tuple[Path, int]:
    """把长谱按小节切成竖条、缩放并二值化/反色，写到 final 目录。

    优先用「合并后的长谱」：一张 33000px 宽的连续谱，按小节线切，每一张都是
    完整小节（不会被劈成两半）。没有合并结果时退回旧的逐屏切法。

    返回 (final_dir, strip_count)。
    """
    crops_dir = job_crops_dir(job_id)
    final_dir = RUNS_DIR / job_id / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    for old in final_dir.glob("*.png"):
        old.unlink()

    scale = opts["scale"]
    index = 0

    # 行首谱号（可选）：合并过一次才有。按与小节同样的缩放/二值化处理，
    # 排版时会贴到每一行行首，于是每行都有谱号 + TAB 记号，像印刷谱。
    header_src = RUNS_DIR / job_id / "row_header.png"
    if header_src.exists():
        try:
            hd = Image.open(header_src).convert("RGB")
            if scale != 1.0:
                hd = hd.resize(
                    (max(1, int(round(hd.width * scale))),
                     max(1, int(round(hd.height * scale)))), RESAMPLE)
            if opts["binarize"] and opts["note_rgb"] is not None:
                hd = extract_note_mask(hd, opts["note_rgb"], opts["tolerance"],
                                       opts["softness"]).convert("RGB")
            if opts["invert"]:
                hd = ImageOps.invert(hd)
            hd.save(final_dir / "_row_header.png")
        except Exception as exc:      # 谱号丢了不影响主体，别让它毁掉导出
            print(f"[行首] 谱号处理失败，跳过：{exc}")

    merged = payload.get("merged")
    merged_path = RUNS_DIR / job_id / "merged.png"
    if merged and merged_path.exists():
        canvas = Image.open(merged_path).convert("RGB")
        cw, ch = canvas.size
        bounds: List[float] = []
        for pair in (merged.get("cells") or []):
            try:
                a, b = float(pair[0]), float(pair[1])
            except (TypeError, ValueError, IndexError):
                continue
            bounds.extend([a, b])
        bounds = sorted({b for b in bounds if 0.0 <= b <= 1.0})
        for i in range(len(bounds) - 1):
            x0 = int(round(cw * bounds[i]))
            x1 = int(round(cw * bounds[i + 1]))
            if x1 - x0 < 4:
                continue
            strip = canvas.crop((x0, 0, x1, ch))
            if scale != 1.0:
                nw = max(1, int(round(strip.width * scale)))
                nh = max(1, int(round(strip.height * scale)))
                strip = strip.resize((nw, nh), RESAMPLE)
            if opts["binarize"] and opts["note_rgb"] is not None:
                strip = extract_note_mask(strip, opts["note_rgb"], opts["tolerance"], opts["softness"]).convert("RGB")
            if opts["invert"]:
                strip = ImageOps.invert(strip)
            strip.save(final_dir / f"final_{index:04d}.png")
            index += 1
        if index:
            return _finish_final_strips(final_dir, index, opts)

    for item in payload.get("images") or []:
        src_path = crops_dir / item.get("file", "")
        if not src_path.exists():
            continue
        img = Image.open(src_path).convert("RGB")
        iw, ih = img.size
        crop = item.get("crop") or {}
        c_l = max(0.0, min(1.0, float(crop.get("l", 0.0))))
        c_r = max(c_l, min(1.0, float(crop.get("r", 1.0))))
        c_t = max(0.0, min(1.0, float(crop.get("t", 0.0))))
        c_b = max(c_t, min(1.0, float(crop.get("b", 1.0))))
        y0 = int(round(ih * c_t))
        y1 = int(round(ih * c_b))
        measures = [float(m) for m in (item.get("measures") or [])]
        bounds = [c_l] + sorted(m for m in measures if c_l < m < c_r) + [c_r]
        bounds = sorted(set(bounds))
        # 先把整条按 crop 的上下界裁出来，再削掉边缘混进来的视频画面背景带
        # （自动检测的框顶部常多带 12~18px 实拍画面，导出后每行头顶一条深色横带）。
        # 整条统一裁一次而不是逐条裁，保证同一行里各条高度一致、底边对齐。
        band = trim_background_edges(img.crop((0, y0, iw, y1)))
        bh = band.height
        bw = band.width
        for i in range(len(bounds) - 1):
            # 用 band 自己的宽度：trim 可能把右侧 6px 黑边裁掉，比例换算要跟着变
            x0 = int(round(bw * bounds[i]))
            x1 = int(round(bw * bounds[i + 1]))
            if x1 - x0 < 1:
                continue
            strip = band.crop((x0, 0, x1, bh))
            if scale != 1.0:
                nw = max(1, int(round(strip.width * scale)))
                nh = max(1, int(round(strip.height * scale)))
                strip = strip.resize((nw, nh), RESAMPLE)
            if opts["binarize"] and opts["note_rgb"] is not None:
                strip = extract_note_mask(strip, opts["note_rgb"], opts["tolerance"], opts["softness"]).convert("RGB")
            if opts["invert"]:
                strip = ImageOps.invert(strip)
            strip.save(final_dir / f"final_{index:04d}.png")
            index += 1
    return _finish_final_strips(final_dir, index, opts)


def _finish_final_strips(final_dir: Path, index: int,
                         opts: Dict[str, Any]) -> tuple[Path, int]:
    """收尾：小节级去重 + 非谱画面过滤，然后把留下的文件重新连续编号。

    为什么放在这里：`prepare_final_strips` 有两条分支（长谱按小节切 / 退回逐屏切），
    两条都会把竖条写进同一个 final 目录，所以在这一层做一次就够了，不用改两处。

    为什么要重新编号：后面排版和 PDF 是**按文件名顺序**取图的（glob 排序），
    删掉中间几条后会留下空洞，虽然不影响取图，但日志里「第 N 张」会和实际对不上。
    重编号后序号连续，排查时一眼能对上。
    """
    dedupe = bool(opts.get("dedupe_measures", True))
    drop_non_tab = bool(opts.get("drop_non_tab", False))
    tier_opt = str(opts.get("dedupe_tier") or "auto")

    # 只处理小节条；`_` 开头的是行首谱号等辅助图，不能参与去重/过滤
    strips = sorted(p for p in final_dir.glob("final_*.png") if not p.name.startswith("_"))
    if not strips:
        return final_dir, index
    if not dedupe and not drop_non_tab:
        return final_dir, index

    # 档位：auto 时按这批切片的实际情况推荐（尽量不用人工选）
    tier = tier_opt
    tier_reason = ""
    if tier == "auto" and dedupe:
        tier, tier_reason, _metrics = tab_dedupe.recommend_tier(strips)
        print(f"[去重] 自动推荐档位：{tier}（{tier_reason}）")
    elif tier == "auto":
        tier = tab_dedupe.DEFAULT_TIER

    # ── 滚动谱：先按「屏」裁掉与上一屏重复的部分 ─────────────────────
    # 逐屏切分时每屏都带上一屏的尾巴，这是「滚动谱大量重复」的主因。
    # 用小节号当主键（探测不到就自动回退到视觉比对）。
    bar_no_mode = str(opts.get("bar_no_mode") or tab_dedupe.BAR_NO_MODE_AUTO)
    screen_stats: Dict[str, Any] = {}
    if dedupe and strips:
        kept_screens, screen_stats = tab_dedupe.dedupe_screens(
            strips, bar_no_mode=bar_no_mode, tier=tier)
        crops = screen_stats.get("crops") or []
        changed = 0
        for p, (x0, x1) in zip(kept_screens, crops):
            if x0 <= 0:
                continue
            try:
                with Image.open(p) as im:
                    im = im.convert("RGB")
                    w, h = im.size
                    x1c = min(int(x1), w)
                    if x0 >= x1c or x1c - x0 < 40:
                        # 整屏都被覆盖 → 丢掉这一屏
                        p.unlink()
                        changed += 1
                        continue
                    im.crop((int(x0), 0, x1c, h)).save(p)
                    changed += 1
            except Exception:
                continue
        if changed:
            print(f"[去重] 滚动谱：裁掉 {changed} 屏的重叠段"
                  f"（小节号={'用' if screen_stats.get('bar_no_used') else '不用'}）")
            # 裁完可能留下「整屏被丢」的空洞，重新连续编号
            rest = sorted(p for p in final_dir.glob("final_*.png")
                          if not p.name.startswith("_"))
            for i, p in enumerate(rest):
                try:
                    p.rename(final_dir / f".rn_{i:04d}.png")
                except OSError:
                    pass
            for p in sorted(final_dir.glob(".rn_*.png")):
                try:
                    p.rename(final_dir / p.name.replace(".rn_", "final_"))
                except OSError:
                    pass
        strips = sorted(p for p in final_dir.glob("final_*.png")
                        if not p.name.startswith("_"))

    kept, stats = tab_dedupe.process_strips(
        strips, dedupe=dedupe, drop_non_tab=drop_non_tab, tier=tier)
    if stats["removed"]:
        # 先把要删的移走再改名，避免「A→B 时 B 还没让位」的覆盖事故
        keep_set = set(kept)
        for p in strips:
            if p not in keep_set:
                try:
                    p.unlink()
                except OSError:
                    pass
        tmp_names = []
        for i, p in enumerate(kept):
            tmp = final_dir / f".tmp_{i:04d}.png"
            try:
                p.rename(tmp)
                tmp_names.append(tmp)
            except OSError:
                tmp_names.append(p)
        for i, p in enumerate(tmp_names):
            try:
                p.rename(final_dir / f"final_{i:04d}.png")
            except OSError:
                pass
        print(f"[去重] {tab_dedupe.summarize(stats)}")
        stats["tier_reason"] = tier_reason
        stats["screens"] = screen_stats
        DEDUPE_REPORT[str(final_dir.parent.name)] = stats

    # ── 纸色归一化（v3.12.2）────────────────────────────────────────
    # 同一支视频里不同时间段的谱纸底色可能偏黄/偏白（拍摄光线、屏幕色温、
    # 视频压缩都会变）。直接拼接就是「白的白黄的黄」。这里逐条把纸色拉回纯白，
    # 墨迹按同一比例拉深 —— 只动亮度和色偏，不改笔画。
    try:
        strips_now = sorted(p for p in final_dir.glob("final_*.png")
                            if not p.name.startswith("_"))
        if strips_now:
            _normalize_strip_paper_color(strips_now)
    except Exception as exc:
        print(f"[归一化] 纸色归一化失败，跳过：{exc}")

    # 目录里实际有多少条，就以实际为准（后面按它排版）
    index = len([p for p in final_dir.glob("final_*.png") if not p.name.startswith("_")])
    return final_dir, index


def _normalize_strip_paper_color(strips) -> None:
    """把每条谱条的纸色拉回纯白、墨迹保持深色（原地改文件）。

    做法：取每条图的「亮部」（>= 该图 85 分位亮度）估计纸色；
    按通道用 255/纸色 的增益把各通道拉平到白，再压一压残留色偏。
    只对亮部做增益缩放，墨迹（暗部）相对保持；不二值化、不丢笔画。
    """
    from PIL import Image as _PILImage
    for p in strips:
        try:
            with _PILImage.open(p) as im:
                rgb = im.convert("RGB")
                import numpy as _np
                arr = _np.asarray(rgb, dtype=_np.float32)
                lum = arr.mean(axis=2)
                paper = _np.percentile(lum, 85)
                if paper < 30:          # 太暗（可能是反色图）→ 不动
                    continue
                # 每通道纸色估计（亮部像素的均值）
                mask = lum >= paper - 8
                if mask.sum() < 100:
                    continue
                paper_rgb = arr[mask].mean(axis=0)     # 纸色的 RGB
                paper_rgb = _np.clip(paper_rgb, 1.0, 255.0)
                gain = 255.0 / paper_rgb               # 拉白增益
                out = _np.clip(arr * gain[None, None, :], 0, 255)
                # 轻度去色（保留一点原色但压向中性）——防止残留色偏
                g = out.mean(axis=2, keepdims=True)
                out = g + (out - g) * 0.25
                _PILImage.fromarray(out.astype(_np.uint8)).save(p)
        except Exception:
            continue


# 包内音轨的 MIME（扩展名 → type）。PDF Score 那边带音频文件时会按扩展名重算一遍，
# 这里写上只是让 JSON 自己看得懂。
_AUDIO_MIME = {
    ".m4a": "audio/mp4",
    ".mp4": "audio/mp4",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".aac": "audio/aac",
    ".ogg": "audio/ogg",
    ".oga": "audio/ogg",
    ".opus": "audio/opus",
    ".flac": "audio/flac",
    ".webm": "audio/webm",
}


def _source_audio_path(job: Dict[str, Any], source: Dict[str, Any]) -> Optional[Path]:
    """这次导出能用的音轨：导入 B 站视频时跟着下下来的 `audio.m4a`（没有就 None）。

    只有 B 站源会有 —— 本地视频的音视频混在一个文件里，不引 ffmpeg 拆不出来。
    """
    if source.get("type") != "bilibili":
        return None
    candidates = [source.get("cache_dir"), job.get("cache_dir")]
    video_path = source.get("video_path")
    if video_path:
        candidates.append(str(Path(video_path).parent))
    seen: set = set()
    for raw in candidates:
        if not raw:
            continue
        directory = Path(raw)
        if directory in seen:
            continue
        seen.add(directory)
        found = find_audio_file(directory)
        if found is not None:
            return found
    return None


# B 站封面(pic) 实际是什么格式按魔数认，别一律当 jpg —— PDF Score 那边靠扩展名定 blob 类型。
_IMAGE_MAGIC = (
    (b"\xff\xd8\xff", "jpg"),
    (b"\x89PNG\r\n\x1a\n", "png"),
    (b"GIF8", "gif"),
    (b"BM", "bmp"),
)


def _image_ext_from_bytes(data: bytes) -> str:
    for magic, ext in _IMAGE_MAGIC:
        if data.startswith(magic):
            return ext
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    if data[4:12] in (b"ftypavif", b"ftypavis"):
        return "avif"
    return "jpg"


def _source_cover(source: Dict[str, Any]) -> Optional[tuple]:
    """这次导出能用的封面 = B 站视频封面。返回 `(包内文件名, 字节)`，拿不到就 None。

    复用历史记录那条 `/api/history/cover` 已经在用的 `_bilibili_real_cover`（自带短 TTL 缓存），
    所以列表里看过的封面不会为导出再拉一次。
    """
    if source.get("type") != "bilibili":
        return None
    cache_dir = source.get("cache_dir")
    key = Path(cache_dir).name if cache_dir else ""
    if not key.startswith("BV"):
        key = str(((source.get("cache") or {}).get("key")) or "")
    if not key:
        return None
    try:
        data = _bilibili_real_cover(key)
    except Exception:
        return None
    if not data:
        return None
    return f"cover.{_image_ext_from_bytes(data)}", data


def _build_layout_pdf(
    job_id: str,
    payload: Dict[str, Any],
    opts: Dict[str, Any],
    source_metadata: VideoMetadata,
    output_pdf: Path,
    geometry: Optional[Dict[str, Any]] = None,
) -> int:
    """把第 4 步的截图按当前排版参数落成一个 PDF，返回页数（**0 = 一张截图都没有**）。

    `geometry` 非空时带出这次排版的像素几何（见 `build_pdf_from_images`），
    导出 psz 要用它算小节线，**不能另写一套排版**。
    """
    final_dir, index = prepare_final_strips(job_id, payload, opts)
    if index == 0:
        return 0
    return build_pdf_from_images(
        final_dir,
        output_pdf,
        margin=opts["margin"],
        spacing=opts["spacing"],
        bg_color=opts["bg_color"],
        text_color=opts["text_color"],
        orientation=opts["orientation"],
        align=opts["align"],
        valign=opts["valign"],
        fit_width=True,
        per_row=opts["per_row"],
        scale=opts["scale"],
        title_lines=opts["title_lines"],
        title_spacing=opts["title_spacing"],
        source_url=source_metadata.source_url,
        geometry=geometry,
    )


@app.post("/api/scroll_engine")
def scroll_engine_start():
    """启动滚动谱引擎（用户在第 2 步明确选择「滚动谱」时）。

    输入：job_id + 可选 region [x,y,w,h] + 可选 polarity(auto/bright/dark)
    行为：后台线程跑 tabextract（定位→扫描→合成→拼接），状态写内存；
          完成后 PDF 落 runs/<job>/scroll/score.pdf，前端轮询 /api/scroll_status。
    """
    ensure_cache_dirs()
    payload = request.get_json(force=True, silent=True) or {}
    try:
        job_id = payload.get("job_id")
        with STORE_LOCK:
            job = JOBS.get(job_id)
        if job is None:
            return json_error("未知的任务。", 404)
        source = SOURCES.get(job.get("source_id"), {})
        src_path = source.get("path")
        if not src_path or not Path(src_path).exists():
            return json_error("源视频不存在，滚动引擎只能处理本地视频。", 400)
        # 已在跑则拒绝重复启动
        st = tab_scroll.scroll_state(job_id)
        if st and st.get("state") in ("queued", "running", "cancelling"):
            return jsonify({"started": False, "state": st.get("state"),
                            "message": "滚动引擎已在运行。"})

        region = payload.get("region")
        region_t = None
        if isinstance(region, (list, tuple)) and len(region) == 4:
            try:
                region_t = tuple(int(v) for v in region)
            except (TypeError, ValueError):
                region_t = None
        polarity = (payload.get("polarity") or "auto").strip().lower()
        if polarity not in ("auto", "bright", "dark"):
            polarity = "auto"
        # 前端可能只给相对区域（y0/y1 或 y0/y1+x0/x1 比例），这里用 cv2 读视频实际尺寸换算成像素
        rel_region = payload.get("rel_region")
        if region_t is None and isinstance(rel_region, dict):
            try:
                y0 = float(rel_region.get("y0", 0.0))
                y1 = float(rel_region.get("y1", 1.0))
                x0 = float(rel_region.get("x0", 0.0))
                x1 = float(rel_region.get("x1", 1.0))
                y0, y1 = min(y0, y1), max(y0, y1)
                x0, x1 = min(x0, x1), max(x0, x1)
                import cv2 as _cv2
                cap = _cv2.VideoCapture(str(src_path))
                vw = int(cap.get(_cv2.CAP_PROP_FRAME_WIDTH))
                vh = int(cap.get(_cv2.CAP_PROP_FRAME_HEIGHT))
                cap.release()
                if vw > 0 and vh > 0:
                    y = max(0, int(vh * y0))
                    h = max(20, int(vh * (y1 - y0)))
                    x = max(0, int(vw * x0))
                    w = max(20, int(vw * (x1 - x0)))
                    # 手动框选通常贴着谱线主体拖，而和弦名/技巧标注住在谱线上方、
                    # 歌词在下方——不外扩就会裁掉（v3.12.6 用户实测《红牌罚下》
                    # 框第一把吉他和弦名被裁）。上界外扩 15% 框高、下界 8%，
                    # 都不越过画面边界。
                    # 双上限：外扩不超过 15% 框高，也不超过 12% 画面高——
                    # 乐队谱多条并排时防止框很大时吃进相邻谱条
                    # （实测乐队总谱相邻系统最小间隙 ~55px，画面高的 5.7%）。
                    pad_up = min(max(6, int(h * 0.15)), max(6, int(vh * 0.12)))
                    pad_down = min(max(4, int(h * 0.08)), max(4, int(vh * 0.08)))
                    y = max(0, y - pad_up)
                    h = min(vh - y, h + pad_up + pad_down)
                    region_t = (x, y, w, h)
            except Exception:
                region_t = None
        title = (payload.get("title") or "").strip()
        out_dir = RUNS_DIR / job_id / "scroll"
        out_pdf = out_dir / "score.pdf"
        tab_scroll.start_scroll_job(job_id, str(src_path), out_pdf,
                                    region=region_t, polarity=polarity,
                                    title=title or source.get("title") or "吉他谱")
        return jsonify({"started": True})
    except Exception as exc:
        return json_error(str(exc), 500)


@app.get("/api/scroll_status")
def scroll_engine_status():
    job_id = request.args.get("job_id") or ""
    st = tab_scroll.scroll_state(job_id)
    if not st:
        return jsonify({"state": "idle"})
    out = {k: v for k, v in st.items() if k != 'cancel'}
    return jsonify(out)


@app.post("/api/scroll_cancel")
def scroll_engine_cancel():
    payload = request.get_json(force=True, silent=True) or {}
    ok = tab_scroll.cancel_scroll_job(str(payload.get("job_id") or ""))
    return jsonify({"cancelled": bool(ok)})


@app.get("/api/jobs/<job_id>/scroll_pdf")
def job_scroll_pdf(job_id: str):
    path = RUNS_DIR / job_id / "scroll" / "score.pdf"
    if not path.exists():
        return json_error("滚动谱 PDF 还没有生成。", 404)
    return send_file(path, mimetype="application/pdf", as_attachment=False)


@app.post("/api/pdf")
def build_pdf():
    ensure_cache_dirs()
    payload = request.get_json(force=True, silent=True) or {}
    try:
        job_id = payload.get("job_id")
        with STORE_LOCK:
            job = JOBS.get(job_id)
        if job is None:
            return json_error("未知的任务。", 404)

        source = SOURCES.get(job.get("source_id"), {})
        source_metadata = metadata_from_dict(source.get("metadata", {}))
        opts = _parse_layout_payload(payload)

        output_pdf = RUNS_DIR / job_id / safe_pdf_name(payload.get("output") or "tablatura.pdf")
        page_count = _build_layout_pdf(job_id, payload, opts, source_metadata, output_pdf)
        if page_count == 0:
            return json_error("没有可导出的截图。")

        update_job(job_id, pdf_name=output_pdf.name, pdf_url=f"/api/jobs/{job_id}/pdf")
        return jsonify({
            "pdf_url": f"/api/jobs/{job_id}/pdf",
            "pdf_name": output_pdf.name,
            "page_count": page_count,
            "dedupe": DEDUPE_REPORT.get(job_id),
        })
    except Exception as exc:
        return json_error(str(exc), 500)


@app.post("/api/psz")
def build_psz():
    """导出 PDF Score 的 `.psz`（改了后缀的 zip）：`score.pdf` + `score.json`，
    B 站源还会带上 `audio.<ext>`（伴奏）与 `cover.<ext>`（视频封面）。

    小节线用的是这次排版本身算出来的几何 —— final 竖条是按小节线切的，每条正好一个小节，
    所以行内首尾两条竖线都标上，PDF Score 那边就能直接点小节跳转，不必再靠谱面识别。
    **每一行都只有两条小节线（= 每行一个小节）时那些小节线不算数**：包里有音频就只写一份
    `pages` 留空的 `score.json`（留住标题与音频对齐），没有音频就干脆不放 `score.json`。
    """
    ensure_cache_dirs()
    payload = request.get_json(force=True, silent=True) or {}
    try:
        job_id = payload.get("job_id")
        with STORE_LOCK:
            job = JOBS.get(job_id)
        if job is None:
            return json_error("未知的任务。", 404)

        source = SOURCES.get(job.get("source_id"), {})
        source_metadata = metadata_from_dict(source.get("metadata", {}))
        opts = _parse_layout_payload(payload)

        raw_name = payload.get("output") or "tablatura.pdf"
        output_pdf = RUNS_DIR / job_id / safe_pdf_name(raw_name)
        geometry: Dict[str, Any] = {}
        page_count = _build_layout_pdf(job_id, payload, opts, source_metadata, output_pdf, geometry)
        if page_count == 0:
            return json_error("没有可导出的截图。")

        title = opts["title_lines"][0] if opts["title_lines"] else (source_metadata.display_title or "")
        audio_file = _source_audio_path(job, source)
        # 音频从 0 秒对齐第 1 小节（下下来的就是整条音轨）。
        audio_meta = None
        if audio_file is not None:
            ext = audio_file.suffix.lower()
            audio_meta = {"name": f"audio{ext}", "type": _AUDIO_MIME.get(ext, "")}

        # 每行都只有两条小节线时 meta 是 None —— 那种小节线什么也没描述出来；
        # 但包里有音频时仍旧要写一份（pages 留空）把标题与音频对齐带过去。
        meta = build_score_meta(geometry, title, audio_meta)
        measure_count = 0
        if meta is not None:
            measure_count = sum(
                max(0, len(system.get("bars") or []) - 1)
                for page in meta["pages"]
                for system in page["systems"]
            )
        cover = _source_cover(source)

        output_psz = RUNS_DIR / job_id / safe_output_name(raw_name, ".psz")
        with zipfile.ZipFile(output_psz, "w") as zf:
            if meta is not None:
                zf.writestr(
                    "score.json",
                    json.dumps(meta, ensure_ascii=False, indent=2).encode("utf-8"),
                    compress_type=zipfile.ZIP_DEFLATED,
                )
            if audio_file is not None:
                # AAC 本身就是压缩过的，再 deflate 只是白费时间。
                zf.write(audio_file, audio_meta["name"], compress_type=zipfile.ZIP_STORED)
            if cover is not None:
                zf.writestr(cover[0], cover[1], compress_type=zipfile.ZIP_STORED)
            # PDF 本身已是压缩过的图像，再 deflate 只是白费时间。
            zf.write(output_pdf, "score.pdf", compress_type=zipfile.ZIP_STORED)

        update_job(job_id, psz_name=output_psz.name, psz_url=f"/api/jobs/{job_id}/psz")
        return jsonify({
            "psz_url": f"/api/jobs/{job_id}/psz",
            "psz_name": output_psz.name,
            "page_count": page_count,
            "measure_count": measure_count,
            "has_meta": meta is not None,
            "has_audio": audio_file is not None,
            "has_cover": cover is not None,
        })
    except Exception as exc:
        return json_error(str(exc), 500)


@app.post("/api/long_image")
def build_long_image_route():
    ensure_cache_dirs()
    payload = request.get_json(force=True, silent=True) or {}
    try:
        job_id = payload.get("job_id")
        with STORE_LOCK:
            job = JOBS.get(job_id)
        if job is None:
            return json_error("未知的任务。", 404)

        source = SOURCES.get(job.get("source_id"), {})
        source_metadata = metadata_from_dict(source.get("metadata", {}))
        opts = _parse_layout_payload(payload)

        final_dir, index = prepare_final_strips(job_id, payload, opts)
        if index == 0:
            return json_error("没有可导出的截图。")

        output_png = RUNS_DIR / job_id / safe_pdf_name(payload.get("output")).replace(".pdf", ".png")
        build_long_image(
            final_dir,
            output_png,
            page_width=1654,
            margin=opts["margin"],
            spacing=opts["spacing"],
            bg_color=opts["bg_color"],
            text_color=opts["text_color"],
            align=opts["align"],
            valign=opts["valign"],
            fit_width=True,
            per_row=opts["per_row"],
            scale=opts["scale"],
            title_lines=opts["title_lines"],
            title_spacing=opts["title_spacing"],
            source_url=source_metadata.source_url,
        )
        update_job(job_id, long_name=output_png.name)
        return jsonify({
            "long_url": f"/api/jobs/{job_id}/long_image",
            "long_name": output_png.name,
        })
    except Exception as exc:
        return json_error(str(exc), 500)


@app.post("/api/merge")
def start_merge():
    """把所有截图拼成一条长谱（后台跑，前端轮询 /api/merge）。

    为什么要有这一步：这个视频的谱是一整条横着滚的，每一屏的左右边缘都切在
    小节中间。逐屏按小节切，首尾必然是半个小节 —— 导出图里一个小节被劈成
    两张。拼成长谱之后半截自然接上，再按小节线切就每一张都完整。
    """
    ensure_cache_dirs()
    payload = request.get_json(force=True, silent=True) or {}
    job_id = payload.get("job_id")
    with STORE_LOCK:
        job = JOBS.get(job_id)
    if job is None:
        return json_error("未知的任务。", 404)
    with MERGE_LOCK:
        cur = MERGE_STATE.get(job_id) or {}
    if cur.get("state") == "running":
        return jsonify({"started": False, "message": "已经在合并了"})
    with MERGE_LOCK:
        MERGE_STATE[job_id] = {"state": "queued", "progress": 0, "message": "排队中"}
    threading.Thread(target=run_merge_job, args=(job_id, payload), daemon=True).start()
    return jsonify({"started": True})


@app.get("/api/merge")
def merge_status():
    job_id = request.args.get("job_id") or ""
    with MERGE_LOCK:
        state = dict(MERGE_STATE.get(job_id) or {})
    if not state:
        saved = RUNS_DIR / job_id / "merged.json"
        if saved.exists():
            try:
                data = json.loads(saved.read_text(encoding="utf-8"))
                return jsonify({"state": "done", "progress": 100, **data})
            except Exception:
                pass
        state = {"state": "idle", "progress": 0, "message": "还没合并"}
    return jsonify(state)


MERGE_STATE: Dict[str, Any] = {}
MERGE_LOCK = threading.Lock()


def _merge_set(job_id: str, **_kw) -> None:
    with MERGE_LOCK:
        MERGE_STATE.setdefault(job_id, {}).update(_kw)


def _friendly_merge_error(exc: BaseException) -> str:
    """把底层库的英文异常翻成用户看得懂的一句话。

    以前 np.maximum 尺寸不匹配时，界面上直接显示
    「operands could not be broadcast together with shapes (295,1258) (295,1293)」，
    既看不出是哪里出问题，也不知道该做什么。
    """
    text = str(exc) or exc.__class__.__name__
    low = text.lower()
    if "could not be broadcast" in low or "broadcast together" in low:
        return ("各屏截图的尺寸不一致，拼不到一起。"
                "请确认这些截图来自同一个视频、同一分辨率；"
                "混进来的那张删掉或重新合并一次。")
    if "unpack" in low:
        return "这张谱面的结构没认出来（可能框选区域不对），请回到上一步重新框选。"
    if isinstance(exc, MemoryError):
        return "内存不够了（截图太多或视频太长），先缩短时间区间再合并。"
    return text


def run_merge_job(job_id: str, payload: Dict[str, Any]) -> None:
    """把截图拼成长谱、定小节线、切成等宽小节，存 merged.png + merged.json。"""
    try:
        crops_dir = job_crops_dir(job_id)
        items = payload.get("images") or []
        if not items:
            raise RuntimeError("没有截图可合并。")

        # 同一视频的每一屏，裁剪框必须一模一样 —— 横向范围一变，拼出来就是错位或拉伸。
        # 界面上只要单独拖过某张图的框（或自动裁剪只对部分图给出了不同结果），
        # 每张的 l/r 就不同，像素宽差几十，叠合时直接抛
        # 「operands could not be broadcast together with shapes (295,1258) (295,1293)」。
        # 这里按「出现最多的那组比例」统一，个别被改坏的跟着回归。
        def _crop_key(c: Dict[str, Any]) -> Tuple[float, float, float, float]:
            return (round(float(c.get("l", 0.0) or 0.0), 3),
                    round(float(c.get("r", 1.0) or 1.0), 3),
                    round(float(c.get("t", 0.0) or 0.0), 3),
                    round(float(c.get("b", 1.0) or 1.0), 3))

        keys = [_crop_key(it.get("crop") or {}) for it in items]
        common, n_common = collections.Counter(keys).most_common(1)[0]
        if n_common < len(keys):
            print(f"[合并] {len(keys) - n_common} 张截图的裁剪框与多数不一致，"
                  f"已统一为 l={common[0]} r={common[1]} t={common[2]} b={common[3]}")
        for it in items:
            it["crop"] = {"l": common[0], "r": common[1], "t": common[2], "b": common[3]}
        crop_fixed = len(keys) - n_common

        def build_bands(full_width: bool = False) -> Tuple[List[Any], List[Any]]:
            """按每屏 crop 裁切并清洗。full_width=True 时忽略左右裁剪（只保留上下）。

            左右放宽是给「重叠不足」准备的：模板匹配只能往右找 w-tw 那么远，
            步长一大就永远找不到正确位置，长谱会拼成乱序。
            """
            bs: List[Any] = []
            hs: List[Any] = []
            total = len(items)
            for i, item in enumerate(items):
                _merge_set(job_id, progress=int(88 * i / max(1, total)),
                           message="清洗第 %d/%d 屏" % (i + 1, total))
                src = crops_dir / str(item.get("file") or "")
                if not src.exists():
                    continue
                img = Image.open(src).convert("RGB")
                iw, ih = img.size
                crop = item.get("crop") or {}
                c_t = max(0.0, min(1.0, float(crop.get("t", 0.0))))
                c_b = max(c_t, min(1.0, float(crop.get("b", 1.0))))
                y0, y1 = int(round(ih * c_t)), int(round(ih * c_b))
                if full_width:
                    x0, x1 = 0, iw
                else:
                    c_l = max(0.0, min(1.0, float(crop.get("l", 0.0))))
                    c_r = max(c_l, min(1.0, float(crop.get("r", 1.0))))
                    x0, x1 = int(round(iw * c_l)), int(round(iw * c_r))
                if y1 - y0 < 20 or x1 - x0 < 200:
                    continue
                band, hole = tab_stitch.clean_band_ex(img.crop((x0, y0, x1, y1)))
                bs.append(np.asarray(band.convert("L")))
                hs.append(hole)
            return bs, hs

        bands, holes = build_bands()

        if len(bands) < 2:
            raise RuntimeError("截图太少，拼不起来（至少 2 屏）。")

        sizes = sorted({(int(b.shape[1]), int(b.shape[0])) for b in bands})
        if len(sizes) > 1:
            print(f"[合并] 截图尺寸不一致：{sizes}（按最多的那种归一）")

        _merge_set(job_id, progress=90, message="拼接 %d 屏" % len(bands))
        canvas, stats = tab_stitch.stitch(bands, holes)

        # 画面太窄就拼不出来：模板只能往右搜 w-tw 那么远，真实步长一大就永远
        # 匹配不到（实测这个视频每屏前进 1248px，画面裁到 1293px 只剩 45px 重叠，
        # 长谱会拼成乱序）。这时把左右放宽到整屏重拼一次 —— 上下仍按用户的框裁。
        bw = int(bands[0].shape[1])
        step = int(stats.get("step") or 0)
        tw = max(160, int(bw * 0.3))
        zoomed = common[1] - common[0] < 0.995
        # 匹配质量差 = 位置根本没找对（而不是“这一屏没动”）：置信度低、或者
        # 十几屏里只有一两屏拼上了，这两种都当成“搜不到位移”处理。
        weak = (float(stats.get("confidence") or 0.0) < 0.55
                or stats.get("advances", 0) < max(1, len(bands) // 4))
        if zoomed and (weak or (step and step + tw + 8 > bw)):
            _merge_set(job_id, progress=92, message="左右范围太窄，放宽后重拼")
            wide_bands, wide_holes = build_bands(full_width=True)
            if len(wide_bands) >= 2:
                print(f"[合并] 左右裁得太窄（宽 {bw}px、步长 {step}px，重叠不够），"
                      f"已放宽到整屏 {int(wide_bands[0].shape[1])}px 重拼")
                bands, holes = wide_bands, wide_holes
                canvas, stats = tab_stitch.stitch(bands, holes)
                stats["widened"] = True

        # ── 拼接验收：没拼成 / 拼坏了，就别拿去排版 ──────────────────────
        # 46 支网络谱视频实测出三种必须拦下的情况，否则 PDF 会「静默丢内容」：
        #   ① 一屏都没拼上（advances=0）：长谱宽度 == 单屏宽，却仍算「拼接成功」，
        #      后面只按这一屏切小节，导出的 PDF 只剩全片的 1/12（实测 03/14/15）；
        #   ② 大半屏没拼上（39 号 38 屏只拼上 7 屏、置信度 0.044）：长谱里是重影、
        #      发灰、黑块，肉眼就看得出来是坏的；
        #   ③ 置信度过低（48 号 0.134）：接缝处明显错位。
        # 这三类一律退回「逐屏切分」——小节可能切在半截，但内容一条都不会少。
        band_w = int(bands[0].shape[1])
        advances = int(stats.get("advances") or 0)
        conf = float(stats.get("confidence") or 0.0)
        need = max(1, int(round((len(bands) - 1) * 0.5)))
        if canvas.shape[1] < band_w * 1.5 or advances < need or conf < 0.5:
            raise RuntimeError(
                "这套谱每屏之间的重叠不够（%d 屏只对齐了 %d 屏），拼不成一条连续的长谱；"
                "已按逐屏切分导出，每屏都是完整的一段。" % (len(bands), advances))

        # 拼好的长谱上偶尔还有几条贯穿谱带的窄白缝（某一屏那个位置只有播放线，
        # 洞被挖掉后又没有第二屏盖上来）。横线是水平的，直接抄左邻列就能补齐，
        # 不补的话肉眼看就是“谱线断了一截”。
        staff = tab_stitch.find_staff_range(canvas)
        if staff is not None:
            fixed = tab_stitch._repair_blank_columns(canvas, staff[0] - 2, staff[3] + 2)
            if fixed:
                print(f"[合并] 补掉 {fixed} 条竖向白缝")

        _merge_set(job_id, progress=95, message="定小节线")
        bars, mw, rng = tab_stitch.find_barlines(canvas)
        if rng is None or len(bars) < 4:
            # 长谱是拼好了的，只是这套谱没有能认出来的小节线（有的是通谱、有的是
            # 手写谱）。逐屏切分虽然会切在小节中间，但内容完整，比丢掉整条长谱好。
            raise RuntimeError(
                "长谱拼好了，但这套谱没认出小节线，已按逐屏切分导出（每屏完整一段）。"
                "也可以返回上一步手动调小节线。")

        top_top, _top_bot, _tab_top, tab_bot = rng
        top = max(0, top_top - 22)
        bot = min(canvas.shape[0], tab_bot + 8)
        # 开头那个速度标记（♩=98）是横跨第一节小节线的，光靠“行首谱号”抹不掉它
        # 落在第一小节里的尾巴。这里把第一小节左端、谱表上方那一窄条一并抹白 ——
        # 代价是第一小节的小节号也没了，比每行都挂着半截 “=98” 干净得多。
        # 只抹 70px 宽、且只抹谱表以上，正常音符不会碰到（高音加线也只在这条线附近）。
        head_y = top_top - 2
        if head_y > 2 and bars[0] + 70 <= canvas.shape[1]:
            canvas[:head_y, bars[0]:bars[0] + 70] = 255
        canvas = canvas[top:bot]
        # 行首谱号：正常印刷谱每一行开头都有谱号/TAB 记号，只给第一行的话后面
        # 每行都像从半路开始。这里从长谱最左端抠一块，排版时贴到每行行首。
        header = tab_stitch.row_header(canvas, bars, 0, canvas.shape[0])
        cells, _imgs, _hdr = tab_stitch.cut_cells(canvas, bars, mw, 0, canvas.shape[0])

        run_dir = RUNS_DIR / job_id
        run_dir.mkdir(parents=True, exist_ok=True)
        out_png = run_dir / "merged.png"
        Image.fromarray(canvas).save(out_png)
        if header is not None:
            header.save(run_dir / "row_header.png")

        width = canvas.shape[1]
        fractions = [[round(a / width, 6), round(b / width, 6)] for a, b in cells]
        meta = {
            "width": int(width),
            "height": int(canvas.shape[0]),
            "measure_width": round(float(mw), 1),
            "cells": fractions,
            "header_width": int(header.width) if header is not None else 0,
            "stats": {
                "bands": stats.get("bands"),
                "advances": stats.get("advances"),
                "step": stats.get("step"),
                "overlap": stats.get("overlap"),
                "skipped": stats.get("skipped"),
                "resized": stats.get("resized"),
                "dropped": stats.get("dropped"),
                "crop_fixed": crop_fixed,
                "widened": bool(stats.get("widened")),
                "confidence": stats.get("confidence"),
            },
            "url": f"/api/jobs/{job_id}/merged",
        }
        (run_dir / "merged.json").write_text(
            json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        with MERGE_LOCK:
            MERGE_STATE[job_id] = {"state": "done", "progress": 100, **meta}
        print(f"[合并] {len(bands)} 屏 -> {width}px, {len(cells)} 小节, "
              f"步长 {stats.get('step')} 重叠 {stats.get('overlap')}")
    except Exception as exc:
        msg = _friendly_merge_error(exc)
        with MERGE_LOCK:
            MERGE_STATE[job_id] = {"state": "error", "progress": 0,
                                   "error": msg, "message": msg}
        print(f"[合并] 失败：{exc}")


@app.get("/api/jobs/<job_id>/merged")
def job_merged(job_id: str):
    path = RUNS_DIR / job_id / "merged.png"
    if not path.exists():
        return json_error("还没有合并结果。", 404)
    return send_file(path, mimetype="image/png", max_age=0)


@app.post("/api/analyze_duplicates")
def analyze_duplicates_route():
    """分析当前截图的重复程度 —— **只分析、不删任何内容**。

    给第 3 步的「无重复 / 少量重复 / 大量重复」提示用，
    并返回逐条明细与「像但不完全一样」的存疑项，供人工快速筛选。
    """
    ensure_cache_dirs()
    payload = request.get_json(force=True, silent=True) or {}
    try:
        job_id = payload.get("job_id")
        with STORE_LOCK:
            job = JOBS.get(job_id)
        if job is None:
            return json_error("未知的任务。", 404)
        crops_dir = job_crops_dir(job_id)
        files = payload.get("files") or []
        # 也接受前端只传 job_id：这时分析这个 job 的全部 crop_*.png
        if not files:
            files = sorted(p.name for p in crops_dir.glob("crop_*.png"))
        paths = [crops_dir / str(f) for f in files]
        paths = [p for p in paths if p.exists()]
        if not paths:
            return jsonify({"level": "none", "summary": "还没有截图可分析",
                            "rows": [], "suspect": [], "input": 0})
        result = tab_dedupe.analyze_duplicates(paths)
        return jsonify(result)
    except Exception as exc:
        return json_error(str(exc), 500)


@app.post("/api/detect_measures")
def detect_measures():
    ensure_cache_dirs()
    payload = request.get_json(force=True, silent=True) or {}
    try:
        job_id = payload.get("job_id")
        with STORE_LOCK:
            job = JOBS.get(job_id)
        if job is None:
            return json_error("未知的任务。", 404)
        crops_dir = job_crops_dir(job_id)
        files = payload.get("files") or []
        coefficient_horizontal = parse_float(
            payload.get("coefficient_horizontal"), "coefficient_horizontal", 0.7
        )
        coefficient_vertical = parse_float(
            payload.get("coefficient_vertical"), "coefficient_vertical", 0.8
        )
        note_rgb = parse_optional_note_color(payload.get("note_color"))
        tolerance = parse_float(payload.get("tolerance"), "tolerance", 300.0)
        softness = parse_float(payload.get("softness"), "softness", 90.0)
        results: Dict[str, List[float]] = {}
        # 第一趟：检测 + 精修，顺便收集各屏估出的小节像素宽
        detected: List[Dict[str, Any]] = []
        for name in files:
            src = crops_dir / name
            if not src.exists():
                continue
            img = Image.open(src).convert("RGB")
            w = img.width
            # 默认直接拿原图检测。**不要**先 neutralize_highlight：实测它把谱表横线
            # 一起中和掉，detect_horizontal_lines 定位失败后只能走启发式，于是音符
            # 符干全被当成小节线 —— 同一张图原图检出 7 条，neutralize 后变 28 条
            # （间隔 24px 正好是符干间距）。只有用户明确指定了「音符颜色」时才走掩膜。
            if note_rgb is not None:
                probe_img = preprocess_for_detection(img, note_rgb, tolerance, softness)
            else:
                probe_img = img
            bars = detect_measure_barlines(
                probe_img,
                coefficient_horizontal=coefficient_horizontal,
                coefficient_vertical=coefficient_vertical,
            )
            bars, m = refine_barlines(bars, w)
            detected.append({"name": name, "w": w, "bars": bars, "m": m})

        # 同一视频同一版式，一小节的像素宽基本恒定。拿各屏 m 的中位数当全局基准，
        # 给「一屏里一条线都没检出」的图兜底等距切分 —— 否则那一屏会以整张 1920 宽
        # 混进等列网格，把整行缩放系数压到 0.4，行高只有别人的一半。
        known = [d["m"] for d in detected if d["m"] > 0]
        global_m = float(np.median(known)) if known else 0.0

        for d in detected:
            name, w, bars = d["name"], d["w"], d["bars"]
            if len(bars) < 2 and global_m > 0:
                n = int(round(w / global_m))
                if n >= 2:
                    step = w / float(n)
                    bars = [int(round(step * i)) for i in range(1, n)]
            results[name] = [round(b / w, 5) for b in bars]
        return jsonify({"measures": results, "measure_width": round(global_m, 1)})
    except Exception as exc:
        return json_error(str(exc), 500)


@app.post("/api/stitch")
def stitch_offsets():
    ensure_cache_dirs()
    payload = request.get_json(force=True, silent=True) or {}
    try:
        job_id = payload.get("job_id")
        with STORE_LOCK:
            job = JOBS.get(job_id)
        if job is None:
            return json_error("未知的任务。", 404)
        crops_dir = job_crops_dir(job_id)
        files = payload.get("files") or []
        coefficient_horizontal = parse_float(
            payload.get("coefficient_horizontal"), "coefficient_horizontal", 0.7
        )
        coefficient_vertical = parse_float(
            payload.get("coefficient_vertical"), "coefficient_vertical", 0.8
        )
        max_width = int(parse_float(payload.get("max_width"), "max_width", 600))
        note_rgb = parse_optional_note_color(payload.get("note_color"))
        tolerance = parse_float(payload.get("tolerance"), "tolerance", 300.0)
        softness = parse_float(payload.get("softness"), "softness", 90.0)
        images: List[Image.Image] = []
        for name in files:
            src = crops_dir / name
            if not src.exists():
                continue
            images.append(Image.open(src).convert("RGB"))
        seams = (
            compute_stitch_seams(
                images,
                max_width=max_width,
                coefficient_horizontal=coefficient_horizontal,
                coefficient_vertical=coefficient_vertical,
                note_rgb=note_rgb,
                tolerance=tolerance,
                softness=softness,
            )
            if len(images) >= 2
            else []
        )
        return jsonify({
            "seams": [
                [round(s[0], 5), round(s[1], 5)] for s in seams
            ]
        })
    except Exception as exc:
        return json_error(str(exc), 500)


@app.post("/api/import_image")
def import_image():
    ensure_cache_dirs()
    job_id = request.form.get("job_id")
    upload = request.files.get("file")
    try:
        if not job_id:
            return json_error("缺少 job_id。")
        with STORE_LOCK:
            job = JOBS.get(job_id)
        if job is None:
            return json_error("未知的任务。", 404)
        if not upload or not upload.filename:
            return json_error("没有收到图片。")
        original_name = secure_filename(upload.filename)
        suffix = Path(original_name).suffix.lower()
        if suffix not in ALLOWED_IMAGE_EXTENSIONS:
            return json_error("不支持的图片格式。")
        crops_dir = job_crops_dir(job_id)
        crops_dir.mkdir(parents=True, exist_ok=True)
        out_name = f"img_{uuid.uuid4().hex[:10]}{suffix}"
        upload.save(crops_dir / out_name)
        with Image.open(crops_dir / out_name) as im:
            w, h = im.size
        return jsonify({
            "file": out_name,
            "url": f"/api/captures/{job_id}/{out_name}",
            "w": w,
            "h": h,
        })
    except ValueError as exc:
        return json_error(str(exc), 400)
    except Exception as exc:
        return json_error(str(exc), 500)


@app.post("/api/insert_captures")
def insert_captures():
    ensure_cache_dirs()
    payload = request.get_json(force=True, silent=True) or {}
    try:
        job_id = payload.get("job_id")
        with STORE_LOCK:
            job = JOBS.get(job_id)
        if job is None:
            return json_error("未知的任务。", 404)

        video_path_str = job.get("video_path")
        capture_params = job.get("capture_params") or {}
        if not video_path_str or not Path(video_path_str).exists():
            return json_error("视频源不可用，无法插入。", 409)

        t_start = parse_float(payload.get("t_start"), "t_start")
        t_end = parse_float(payload.get("t_end"), "t_end")
        if t_end <= t_start:
            return json_error("t_end 必须大于 t_start。")

        sample_every = parse_float(payload.get("sample_every"), "sample_every", 0.5)
        eps = max(sample_every, 0.1)
        start = t_start + eps
        end = t_end - eps
        if end <= start:
            return jsonify({"captures": []})

        crops_dir = job_crops_dir(job_id)
        crops_dir.mkdir(parents=True, exist_ok=True)

        band_half_width = int(capture_params.get("band_half_width", 90))
        min_band_pixels = int(capture_params.get("min_band_pixels", 20))
        target_tolerance = int(capture_params.get("target_tolerance", 48))
        diff_threshold = float(capture_params.get("diff_threshold", 0.010))
        compare_window = int(capture_params.get("compare_window", 1))
        crop_y_start = float(capture_params.get("crop_y_start", 0.0))
        crop_y_end = float(capture_params.get("crop_y_end", 1))
        crop_x_start = float(capture_params.get("crop_x_start", 0.0))
        crop_x_end = float(capture_params.get("crop_x_end", 1.0))

        with STORE_LOCK:
            job_captures = list(job.get("captures", []))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_crops = Path(tmp) / "crops"
            stats = extract_unique_crops(
                video_path=Path(video_path_str),
                crops_dir=tmp_crops,
                sample_every_sec=sample_every,
                crop_y_start_ratio=crop_y_start,
                crop_y_end_ratio=crop_y_end,
                crop_x_start_ratio=crop_x_start,
                crop_x_end_ratio=crop_x_end,
                diff_threshold=diff_threshold,
                compare_window=compare_window,
                start_sec=start,
                end_sec=end,
                save_cleaned=False,
                band_half_width=band_half_width,
                min_band_pixels=min_band_pixels,
                target_tolerance=target_tolerance,
            )
            if stats.captures_kept == 0:
                return jsonify({"captures": []})

            times = {}
            times_path = tmp_crops / "times.json"
            if times_path.exists():
                try:
                    with times_path.open("r", encoding="utf-8") as fh:
                        times = json.load(fh)
                except (OSError, ValueError):
                    times = {}

            new_captures = []
            for p in sorted(tmp_crops.glob("*.png")):
                t = float(times.get(p.name, 0.0))
                out_name = f"ins_{uuid.uuid4().hex[:10]}_{p.name}"
                try:
                    with Image.open(p) as img:
                        w, h = img.size
                except Exception:
                    continue
                (crops_dir / out_name).write_bytes(p.read_bytes())
                new_captures.append(
                    {
                        "file": out_name,
                        "url": f"/api/captures/{job_id}/{out_name}",
                        "t": t,
                        "w": w,
                        "h": h,
                    }
                )

        insert_index = int(parse_float(payload.get("index"), "index", len(job_captures)))
        insert_index = max(0, min(insert_index, len(job_captures)))
        job_captures[insert_index:insert_index] = new_captures
        update_job(
            job_id,
            captures=job_captures,
            updated_at=time.time(),
        )

        return jsonify({"captures": new_captures})
    except ValueError as exc:
        return json_error(str(exc), 400)
    except Exception as exc:
        return json_error(str(exc), 500)


@app.post("/api/split_image")
def split_image():
    ensure_cache_dirs()
    payload = request.get_json(force=True, silent=True) or {}
    try:
        job_id = payload.get("job_id")
        with STORE_LOCK:
            job = JOBS.get(job_id)
        if job is None:
            return json_error("未知的任务。", 404)
        crops_dir = job_crops_dir(job_id)
        src = crops_dir / payload.get("file", "")
        if not src.exists():
            return json_error("未知的截图。", 404)
        img = Image.open(src).convert("RGB")
        w, h = img.size
        if h < MIN_SPLIT_PX * 2:
            return json_error("图片高度不足，无法继续分割。", 400)
        y = parse_float(payload.get("y"), "y", 0.5)
        cut = int(round(h * y))
        cut = max(MIN_SPLIT_PX, min(h - MIN_SPLIT_PX, cut))
        top = img.crop((0, 0, w, cut))
        bottom = img.crop((0, cut, w, h))
        stem = Path(payload.get("file", "x")).stem
        out_top = f"sp_{stem}_top_{uuid.uuid4().hex[:6]}.png"
        out_bottom = f"sp_{stem}_bot_{uuid.uuid4().hex[:6]}.png"
        top.save(crops_dir / out_top)
        bottom.save(crops_dir / out_bottom)
        return jsonify({
            "parts": [
                {"file": out_top, "url": f"/api/captures/{job_id}/{out_top}", "w": top.width, "h": top.height},
                {"file": out_bottom, "url": f"/api/captures/{job_id}/{out_bottom}", "w": bottom.width, "h": bottom.height},
            ]
        })
    except ValueError as exc:
        return json_error(str(exc), 400)
    except Exception as exc:
        return json_error(str(exc), 500)


@app.post("/api/merge_image")
def merge_image():
    ensure_cache_dirs()
    payload = request.get_json(force=True, silent=True) or {}
    try:
        job_id = payload.get("job_id")
        with STORE_LOCK:
            job = JOBS.get(job_id)
        if job is None:
            return json_error("未知的任务。", 404)
        crops_dir = job_crops_dir(job_id)
        top_path = crops_dir / payload.get("top", "")
        bottom_path = crops_dir / payload.get("bottom", "")
        if not top_path.exists() or not bottom_path.exists():
            return json_error("未知的截图。", 404)
        def cropped_image(path: Path, crop: Dict[str, Any]) -> Image.Image:
            """按卡片当前的裁剪框取图，再参与纵向拼接。

            以前这里直接开原图拼接：用户把上下裁剪框拖掉过（比如去掉顶部实拍
            画面），合并出来的图上那部分又回来了。没有裁剪参数的旧请求按整图
            处理，保持兼容。
            """
            with Image.open(path) as source:
                image = source.convert("RGB")
            width, height = image.size
            left = max(0.0, min(1.0, float(crop.get("l", 0.0))))
            right = max(left, min(1.0, float(crop.get("r", 1.0))))
            top = max(0.0, min(1.0, float(crop.get("t", 0.0))))
            bottom = max(top, min(1.0, float(crop.get("b", 1.0))))
            box = (round(width * left), round(height * top),
                   round(width * right), round(height * bottom))
            if box[2] <= box[0] or box[3] <= box[1]:
                raise ValueError("裁剪区域过小，无法合并。")
            return image.crop(box)

        top_img = cropped_image(top_path, payload.get("top_crop") or {})
        bottom_img = cropped_image(bottom_path, payload.get("bottom_crop") or {})
        tw, th = top_img.size
        bw, bh = bottom_img.size
        w = max(tw, bw)
        h = th + bh
        merged = Image.new("RGB", (w, h), (255, 255, 255))
        merged.paste(top_img, (0, 0))
        merged.paste(bottom_img, (0, th))
        stem = Path(payload.get("top", "x")).stem
        out_name = f"mg_{stem}_{uuid.uuid4().hex[:6]}.png"
        merged.save(crops_dir / out_name)
        return jsonify({
            "file": out_name,
            "url": f"/api/captures/{job_id}/{out_name}",
            "w": w,
            "h": h,
        })
    except ValueError as exc:
        return json_error(str(exc), 400)
    except Exception as exc:
        return json_error(str(exc), 500)


@app.get("/api/source_image/<source_id>")
def source_image(source_id: str):
    with STORE_LOCK:
        source = SOURCES.get(source_id)
    if source is None or source.get("type") not in IMAGE_LIKE_TYPES:
        return json_error("未知的图片源。", 404)
    if source.get("type") == "pdf":
        return json_error("PDF 源请使用 /api/source_page 预览。", 400)
    return send_file(source["path"])


@app.get("/api/source_info/<source_id>")
def source_info(source_id: str):
    """源的补充信息：PDF 的页数 / 当前 DPI（前端翻页与 DPI 输入框用）。"""
    with STORE_LOCK:
        source = SOURCES.get(source_id)
    if source is None:
        return json_error("未知的源。", 404)
    info = {"type": source.get("type")}
    if source.get("type") == "pdf":
        info["dpi"] = read_capture_dpi(source.get("pdf_dpi"))
        try:
            info["page_count"] = pdf_render.pdf_page_count(Path(source["path"]))
        except PdfRenderError as exc:
            return json_error(str(exc))
        source["page_count"] = info["page_count"]
    return jsonify(info)


@app.get("/api/jobs/<job_id>")
def job_status(job_id: str):
    with STORE_LOCK:
        job = JOBS.get(job_id)
        if job is not None:
            job = dict(job)
            job["logs"] = list(job.get("logs", []))
    if job is None:
        return json_error("未知的任务。", 404)
    return jsonify(job)


@app.get("/api/jobs/<job_id>/pdf")
def job_pdf(job_id: str):
    with STORE_LOCK:
        job = JOBS.get(job_id)
    if job is None or job.get("status") != "done":
        return json_error("PDF 尚未生成。", 404)
    return send_from_directory(RUNS_DIR / job_id, job["pdf_name"], as_attachment=False)


@app.get("/api/jobs/<job_id>/psz")
def job_psz(job_id: str):
    with STORE_LOCK:
        job = JOBS.get(job_id)
    if job is None or job.get("status") != "done":
        return json_error("psz 尚未生成。", 404)
    name = job.get("psz_name")
    if not name or not (RUNS_DIR / job_id / name).exists():
        return json_error("psz 文件不存在。", 404)
    return send_from_directory(RUNS_DIR / job_id, name, as_attachment=False)


@app.get("/api/jobs/<job_id>/long_image")
def job_long_image(job_id: str):
    with STORE_LOCK:
        job = JOBS.get(job_id)
    if job is None or job.get("status") != "done":
        return json_error("长图尚未生成。", 404)
    # 优先用生成时记录的长图文件名；旧会话无 long_name 时回退到固定名推断。
    long_name = job.get("long_name")
    path = RUNS_DIR / job_id / long_name if long_name else None
    if not path or not path.exists():
        fallback = RUNS_DIR / job_id / "tablatura.png"
        if not fallback.exists():
            # 兼容：尝试所有由 pdf_name 派生的 .png。
            base = job.get("pdf_name") or "tablatura.pdf"
            fallback = RUNS_DIR / job_id / (base[:-4] + ".png" if base.lower().endswith(".pdf") else base + ".png")
        if not fallback.exists():
            return json_error("长图文件不存在。", 404)
        path = fallback
    return send_from_directory(RUNS_DIR / job_id, path.name, as_attachment=False)


def _ver_key(v):
    import re as _re
    m = _re.findall(r"\d+", str(v or ""))
    return [int(x) for x in m][:4]


@app.get("/api/latest_version")
def api_latest_version():
    """服务端获取最新 release 版本(首选 Gitee，拉不到再试 GitHub)，避免浏览器403/CORS。"""
    import urllib.request as _ul, re as _re

    import net_tls

    UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/124.0 Safari/537.36"

    def _pull(url, kind):
        req = _ul.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
        out = []
        # 用 net_tls.urlopen：系统 CA 缺中间证书时会自动换 certifi 等候选，
        # 避免 macOS/打包环境下报 CERTIFICATE_VERIFY_FAILED。
        with net_tls.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8", "replace"))
        if not isinstance(data, list):
            return None
        for item in data:
            if not isinstance(item, dict):
                continue
            tag = item.get("tag_name") or item.get("name") or ""
            if not tag:
                continue
            if kind == "github":
                msg = item.get("body") or ""
            else:
                msg = (item.get("message") or "") if (item.get("message") not in (None, "")) \
                    else (item.get("tag_name") or "")
            out.append((_ver_key(tag), tag, msg or ""))
        return out or None

    def _answer(kind, hits):
        uniq = {}
        for _k, tag, msg in hits:
            if tag not in uniq or msg:
                uniq[tag] = msg
        releases = sorted(
            [{"name": tag, "message": msg} for tag, msg in uniq.items()],
            key=lambda r: _ver_key(r["name"]),
            reverse=True,
        )
        top = max(hits, key=lambda h: h[0])
        return jsonify({"version": top[1], "source": kind if top[1] else None, "releases": releases})

    # 1) Gitee tags API
    errors = []
    try:
        api = _pull("https://gitee.com/api/v5/repos/m1ku666/bili-tab-capture/tags?", "gitee")
        if api:
            return _answer("gitee", api)
    except Exception as exc:
        errors.append(f"gitee: {type(exc).__name__}: {exc}")
        api = None
    # 2) GitHub releases 兜底
    try:
        gh = _pull("https://api.github.com/repos/m1ku666/bili-tab-capture/releases?per_page=30", "github")
        if gh:
            return _answer("github", gh)
    except Exception as exc:
        errors.append(f"github: {type(exc).__name__}: {exc}")

    # 两个源都失败：把原因回给前端并留日志，否则这类 TLS/网络问题只能看到"检查更新没反应"。
    detail = "；".join(errors)
    if detail:
        print(f"[更新检查] 获取版本失败（{detail}）")
    return jsonify({"version": None, "source": None, "releases": [], "detail": detail or None})


@app.get("/api/previews/<path:filename>")
def preview_file(filename: str):
    return send_from_directory(PREVIEWS_DIR, filename, as_attachment=False)


if __name__ == "__main__":
    _INSTANCE_MUTEX = None

    def _acquire_instance_mutex():
        """用 Windows 命名互斥量判断「本机是不是已经有一个我在跑」。

        为什么不用「扫 5000~5029 的 /api/version」：实测那套会漏。启动日志里
        13:36:28 起 5000、13:36:32 起 5001、13:36:34 认出了 5000、13:36:36 又起了 5002
        —— 同一份缓存目录被三个进程同时写。根因是 urllib 默认走系统代理
        （本机 http_proxy=127.0.0.1:6723），127.0.0.1 的请求被代理吞掉，
        检测时灵时不灵。互斥量是内核对象，跟代理、端口、解包耗时都无关。

        返回 (是否由本进程首次创建, handle)。拿不到就按「可以启动」处理——
        宁可多开一个，也不能因为锁失败让程序打不开。
        """
        if os.name != "nt":
            return True, None
        try:
            import ctypes
            from ctypes import wintypes

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.CreateMutexW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
            k32.CreateMutexW.restype = wintypes.HANDLE
            ctypes.set_last_error(0)
            handle = k32.CreateMutexW(None, True, "Local\\BiliTabCapture_single_instance")
            if not handle:
                return True, None
            # 183 = ERROR_ALREADY_EXISTS
            return ctypes.get_last_error() != 183, handle
        except Exception:
            return True, None

    def _find_running_instance():
        """找已在跑的自己，返回端口或 None（必须绕开系统代理）。"""
        import json as _json
        import urllib.request as _rq

        # ProxyHandler({}) = 显式空代理，不走 http_proxy/https_proxy 环境变量。
        # 不这么写的话本机代理会把 127.0.0.1 的探测吃掉，于是「没检测到实例」。
        opener = _rq.build_opener(_rq.ProxyHandler({}))
        for p in range(5000, 5030):
            try:
                with opener.open(f"http://127.0.0.1:{p}/api/version", timeout=0.35) as r:
                    data = _json.loads(r.read().decode("utf-8", "replace"))
            except Exception:
                continue
            if isinstance(data, dict) and data.get("app") == "BiliTabCapture":
                return p
        return None

    if not os.environ.get("BTAB_ALLOW_MULTI"):
        _first, _INSTANCE_MUTEX = _acquire_instance_mutex()
        if not _first:
            # 锁在别人手上：等它把 Flask 起起来（解包/初始化可能要十几秒），再开浏览器
            _running = None
            for _ in range(20):
                _running = _find_running_instance()
                if _running:
                    break
                time.sleep(0.5)
            if _running:
                _log_launch("已有实例在 %d 端口，复用并打开浏览器" % _running)
                print(f"已有实例在 {_running} 端口运行，直接打开浏览器。")
                if not os.environ.get("BTAB_NO_BROWSER"):
                    _open_browser(f"http://127.0.0.1:{_running}")
            else:
                _log_launch("已有实例持锁但端口探测不到（可能还在启动），本次不再启动新实例")
                print("已有实例在运行（端口暂未就绪），请稍后刷新浏览器。")
            raise SystemExit(0)

    ensure_cache_dirs()
    # 删除“孤儿”中间产物：某 job/source 生命周期已结束即不再需要(bv/local/img 持久缓存不受影响)
    try:
        n = cleanup_orphan_transient()
        if n:
            print(f"已清理 {n} 个已结束 job/source 的中间产物目录。")
    except Exception:
        pass

    def _port_free(p: int) -> bool:
        import socket as _socket

        with contextlib.closing(_socket.socket()) as s:
            s.settimeout(0.5)
            try:
                s.bind(("127.0.0.1", p))
                return True
            except OSError:
                return False

    # 默认 5000 常被 macOS AirPlay 接收器占用；若被占用则自动改用下一个空闲端口，
    # 避免一启动就报 “Address already in use” 直接退出（表现为“打不开/运行不了”）。
    requested = int(os.environ.get("PORT", "5000"))
    port = requested
    if not _port_free(port):
        for candidate in range(requested + 1, requested + 30):
            if _port_free(candidate):
                port = candidate
                break
        else:
            pass  # 都不空闲则交给 Flask 报错
    if port != requested:
        print(f"端口 {requested} 被占用，已自动改用端口 {port}。")

    url = f"http://127.0.0.1:{port}"
    _log_launch("启动 pid=%d 端口=%d 版本=%s 可执行=%s"
                % (os.getpid(), port, APP_VERSION, sys.executable))
    if not os.environ.get("BTAB_NO_BROWSER"):
        def _later_open():
            _log_launch("后台线程已启动（准备延迟打开浏览器）")
            time.sleep(1.2)
            try:
                _log_launch("打开结果：%s" % _open_browser(url))
            except BaseException as exc:
                _log_launch("打开浏览器时崩溃：%r" % (exc,))

        threading.Thread(target=_later_open, daemon=True).start()
    else:
        _log_launch("BTAB_NO_BROWSER 已设置，不自动打开浏览器")
    print(f"服务器已启动：{url}")
    app.run(host="127.0.0.1", port=port, debug=False, use_reloader=False)
