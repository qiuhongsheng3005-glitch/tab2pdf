# -*- coding: utf-8 -*-
"""导入体检（v3.8 新增）：自动定位谱区、判定翻页/滚动、推荐采样参数。

设计约束：
  · 只用 cv2 / numpy（exe 已打包，零新依赖）
  · 不读全片：按片长分 5 段取样，单次体检目标 < 10 秒
  · 每个结论都带可核对的数字（写进 notes），不做没有依据的猜测

判据来源（均为实测定标，不是拍脑袋）：
  · 谱表线：行方向 Sobel 强度剖面 → 自相关取周期 g → 5/6 条等差数列拟合。
    真谱表 ac 0.35~0.72；暗舞台/排练等负样本 ac 0.33~0.34 且周期落在画面
    粗结构上，故额外限制 4<=g<=34。
  · 翻页 vs 滚动：拿「新帧的左 1/4」去旧帧里匹配求位移。方向必须是这样：
    滚动时内容向左走，旧帧左块已经移出画面，反过来找会永远匹配失败，
    表现为"零位移"从而把滚动谱误判成翻页谱（这个坑踩过一次）。
  · 差异阈值：先用同页相邻帧的噪声底 P90 定标，再留 2 倍余量。
"""
import math

import cv2
import numpy as np

__all__ = ['video_info', 'probe', 'detect_staff_bands', 'guess_crop']

#: 候选裁剪区：覆盖「底部细条 / 底部粗条 / 整屏 / 顶部条」四类常见版式
CAND_ROI = [
    ("bottom", 0.86, 0.14), ("bottom", 0.80, 0.20), ("bottom", 0.72, 0.28),
    ("bottom", 0.64, 0.36), ("bottom", 0.50, 0.50), ("full", 0.00, 1.00),
    ("top", 0.00, 0.22), ("top", 0.00, 0.14),
]

#: 谱线间距的物理尺度（像素，按 1280 宽归一化后）
GAP_MIN, GAP_MAX = 4, 34


# ─────────────────────────────────────────────── 基础
def video_info(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return dict(width=0, height=0, fps=0.0, duration=0.0, ok=False)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    n = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    dur = n / fps if fps > 0 else 0.0
    return dict(width=w, height=h, fps=round(fps, 3), duration=round(dur, 2),
                ok=w > 0 and h > 0)


def _grab(cap, t_ms, max_w=1280):
    """定位到 t 毫秒取一帧 RGB（宽超 max_w 时等比缩小）。"""
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, float(t_ms)))
    except Exception:
        return None
    ok, fr = cap.read()
    if not ok or fr is None:
        return None
    h, w = fr.shape[:2]
    if w > max_w:
        k = max_w / float(w)
        fr = cv2.resize(fr, (max_w, max(1, int(h * k))), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)


def _prep(g):
    """只做 CLAHE。绝不在这里改尺寸：_grab 已经把宽度压到 <=1280，
    再缩放一次会让谱线坐标与调用方的 y 坐标系对不上（踩过一次）。"""
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)


def _gap_range(width):
    """谱线间距的像素范围按分析宽度等比缩放（基准 1280 宽下是 4~34）。"""
    k = width / 1280.0
    return max(2, int(round(4 * k))), max(8, int(round(34 * k)))


def _read_seq(cap, t_ms, count, step_frames=1, max_w=1280):
    """从 t 起连续读 count 帧（每隔 step_frames 取一帧）。

    为什么不用多次 POS_MSEC 定位：实测这个容器上随机定位会落到别的页面，
    相邻帧差异从 0.001 跳到 0.58，直接毁掉"翻页 vs 滚动"的判定。
    """
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, float(t_ms)))
    except Exception:
        return []
    cap.read()                       # seek 后首帧常不完整，丢掉
    out = []
    for _ in range(count):
        ok, fr = cap.read()
        if not ok or fr is None:
            break
        h, w = fr.shape[:2]
        if w > max_w:
            k = max_w / float(w)
            fr = cv2.resize(fr, (max_w, max(1, int(h * k))), interpolation=cv2.INTER_AREA)
        out.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        for _ in range(max(0, step_frames - 1)):
            if not cap.grab():
                break
    return out


def _ac(x, mg=64):
    x = x - x.mean()
    n = len(x)
    mg = max(4, min(mg, n - 3))
    d = float(np.dot(x, x))
    r = np.zeros(mg + 1, np.float32)
    if d < 1e-9:
        return r
    for k in range(1, mg + 1):
        r[k] = float(np.dot(x[:n - k], x[k:])) / d
    return r


# ─────────────────────────────────────────────── 谱表线
def _row_profile(g):
    """行方向响应剖面：每一行有多少比例的列落在"横向边缘最强 15%"里。

    宽横贯的谱线 → 该行接近 1；TAB 数字/符头只会让少数列变强 → 该行偏低。
    """
    gb = cv2.GaussianBlur(g, (3, 3), 0)
    gy = np.abs(cv2.Sobel(gb, cv2.CV_32F, 0, 1, ksize=3))
    prof = (gy > np.percentile(gy, 85)).mean(axis=1).astype(np.float32)
    return np.convolve(prof, np.ones(3) / 3, mode="same")


def detect_staff_bands(gray_roi):
    """定位 ROI 内**所有**谱表（每组 5 或 6 条等距横线）。

    与"只取最强的那一组"不同：先用全局自相关定出谱线间距 g，再沿纵向扫出
    所有符合该间距的 y，从而把一整页的多组谱表都找出来（整屏谱必需）。

    返回 (bands, prepped_gray)；band 为 dict(y0,y1,gap,n,ac,q)，y 相对 ROI。
    """
    g = _prep(gray_roi)
    H = g.shape[0]
    if H < 40:
        return [], g
    prof = _row_profile(g)

    gmin, gmax = _gap_range(g.shape[1])
    r = _ac(prof)
    best = None                    # (score, gap, n, S)
    for gap in range(gmin, min(gmax, len(r) - 2) + 1):
        ac = float(r[gap])
        if ac < 0.22 or ac < float(r[gap - 1]) or ac < float(r[gap + 1]):
            continue               # 只看自相关的局部峰
        for n in (6, 5):
            span = (n - 1) * gap
            L = H - span
            if L < 12:
                continue
            S = np.zeros(L, np.float32)
            for i in range(n):
                S += prof[i * gap:i * gap + L]
            S /= n
            mids = np.zeros(L, np.float32)
            for i in range(n - 1):
                mids += prof[i * gap + gap // 2:i * gap + gap // 2 + L]
            mids /= max(1, n - 1)
            # 线/隙反差：谱线行的响应要明显高于行间
            q = float((S.max() - mids[int(np.argmax(S))]) / max(1e-6, S.max()))
            sc = ac * float(S.max()) * max(0.0, q) * (1.0 + 0.10 * (n - 5))
            if best is None or sc > best[0]:
                best = (sc, gap, n, S, ac)

    if best is None:
        return [], g

    _, gap, n, S, ac = best
    span = (n - 1) * gap
    smax = float(S.max())
    if smax < 0.10:
        return [], g

    # 所有局部极大（阈值按最大值比例，避免"一页只报一组"）
    floor = max(0.22 * smax, 0.06)
    peaks = [y for y in range(1, len(S) - 1)
             if S[y] >= S[y - 1] and S[y] >= S[y + 1] and S[y] >= floor]
    keep = []
    for y in peaks:
        if keep and y - keep[-1] < 0.55 * span:
            if S[y] > S[keep[-1]]:
                keep[-1] = y
        else:
            keep.append(y)
    # 峰可能落在谱表第二、三线上，向前找真正的第一条线
    bands = []
    for y in keep:
        best_shift, best_sum = 0, -1.0
        for sh in range(-gap, gap + 1):
            yy = y + sh
            if yy < 0 or yy + span >= H:
                continue
            s = float(np.mean(prof[[yy + i * gap for i in range(n)]]))
            if s > best_sum:
                best_sum, best_shift = s, sh
        y0 = y + best_shift
        if y0 < 0 or y0 + span >= H:
            continue
        vals = prof[[y0 + i * gap for i in range(n)]]
        mid = float(np.mean([prof[y0 + i * gap + gap // 2] for i in range(n - 1)]))
        q = float((vals.mean() - mid) / max(1e-6, vals.mean()))
        bands.append(dict(y0=int(y0), y1=int(y0 + span), gap=int(gap), n=int(n),
                          ac=round(ac, 3), q=round(q, 3)))
    bands.sort(key=lambda b: b["y0"])
    return bands, g


def _good_bands(bands):
    return [b for b in bands if b["ac"] >= 0.30 and b["n"] in (5, 6)]


# ─────────────────────────────────────────────── 去高亮
def _hl_drop(rgb):
    """去掉播放高亮块与光标，返回灰度。必须用色相，不能按亮度。"""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1].astype(np.int16), hsv[:, :, 2].astype(np.int16)
    m = (((h >= 12) & (h <= 42) & (s > 45) & (v > 110)) |
         ((h >= 85) & (h <= 145) & (s > 90) & (v > 70))).astype(np.uint8)
    if m.mean() > 0.5:
        m[:] = 0
    if m.any():
        m = cv2.dilate(m, np.ones((5, 5), np.uint8))
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if m.any() and (m == 0).any():
        g[m > 0] = int(np.median(g[m == 0]))
    return g


def _key(g, width=320):
    h, w = g.shape
    return cv2.resize(g.astype(np.float32), (width, max(8, int(width * h / max(1, w)))),
                      interpolation=cv2.INTER_AREA)


def _ncc(a, b):
    a = a.ravel().astype(np.float64)
    b = b.ravel().astype(np.float64)
    if a.size != b.size:
        return 0.0
    a -= a.mean()
    b -= b.mean()
    den = math.sqrt(float((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / den) if den > 1e-6 else 0.0


# ─────────────────────────────────────────────── 体检主流程
def guess_crop(bands, frame_w, frame_h, scale, pad_frac=0.9):
    """把检出的谱表合并成一个裁剪矩形，返回相对整帧的 (x0,y0,x1,y1)。"""
    if not bands:
        return None
    pad = int(round(max(b["gap"] for b in bands) * pad_frac))
    y0 = max(0, min(b["y0"] for b in bands) - pad)
    y1 = min(frame_h, max(b["y1"] for b in bands) + pad)
    return (0.0, y0 / float(frame_h), 1.0, y1 / float(frame_h))


def _ink_profile(g):
    """每行的"墨迹"像素占比。

    用法：谱条（TAB / 五线谱）是**整块连续的高墨迹区域**，而实拍/指板/舞台
    的墨迹分散并且密度低。实测三支样本：
      jAki 底部谱条   → 连续块 264~358（画面高 360）
      数摇 底部谱条   → 908~1076（画面高 1080）
      整屏谱          → 峰值仅 0.35，没有占主导的块 → 判为整屏
    所以这一步只用来回答"谱条在哪一条横向带"，不依赖谱线间距，鲁棒得多。
    """
    g = g.astype(np.int16)
    m = float(np.median(g))
    dark = (g < m - 25).mean(axis=1)
    light = (g > m + 25).mean(axis=1)
    return dark if float(dark.std()) >= float(light.std()) else light


def _strip_run(prof, H):
    """在一帧的行剖面里找最长的连续高墨迹块，返回 (y0,y1,peak) 或 None。"""
    if len(prof) < 20:
        return None
    sm = np.convolve(prof, np.ones(11) / 11.0, mode="same")
    peak = float(sm.max())
    if peak < 0.60:                       # 没有占主导的平坦块 → 不是谱条
        return None
    rows = np.where(sm > 0.55 * peak)[0]
    if len(rows) < 10:
        return None
    runs = []
    for y in rows:
        if runs and y - runs[-1][1] <= 6:
            runs[-1][1] = int(y)
        else:
            runs.append([int(y), int(y)])
    runs.sort(key=lambda r: -(r[1] - r[0]))
    y0, y1 = runs[0]
    if (y1 - y0) < max(12, int(0.05 * H)):
        return None
    return y0, y1, peak


def _merge_bands(bands):
    """合并相互重叠的谱表（同一条谱表常被扫出两个相邻位移）。"""
    out = []
    for b in sorted(bands, key=lambda x: -x["q"] * (x["ac"] + 0.2)):
        dup = False
        for o in out:
            ov = min(b["y1"], o["y1"]) - max(b["y0"], o["y0"])
            if ov > 0.35 * min(b["y1"] - b["y0"], o["y1"] - o["y0"]):
                dup = True
                break
        if not dup:
            out.append(b)
    return sorted(out, key=lambda x: x["y0"])


def _crop_rgb(frame, crop):
    """按归一化比例裁出一块（与 tab_extractor.crop_frame_rgb 同语义）。"""
    H, W = frame.shape[:2]
    x0 = int(round(float(crop.get("x_start", 0.0)) * W))
    x1 = int(round(float(crop.get("x_end", 1.0)) * W))
    y0 = int(round(float(crop.get("y_start", 0.0)) * H))
    y1 = int(round(float(crop.get("y_end", 1.0)) * H))
    x0 = max(0, min(W - 2, x0)); x1 = max(x0 + 2, min(W, x1))
    y0 = max(0, min(H - 2, y0)); y1 = max(y0 + 2, min(H, y1))
    return frame[y0:y1, x0:x1]


def _diff_seq(crops):
    """相邻裁框帧的 1-NCC 差异序列（越接近 0 = 越像同一画面）。"""
    ds = []
    for a, b in zip(crops, crops[1:]):
        if a.size == 0 or b.size == 0:
            continue
        ka, kb = _key(_hl_drop(a)), _key(_hl_drop(b))
        if ka.shape != kb.shape:
            continue
        ds.append(1.0 - _ncc(ka, kb))
    return ds


def _measure_scroll_pxps(cap, crop, t_ms, fps):
    """在裁框内用模板匹配估计横向推进速度（像素/秒，按分析宽度）。"""
    fstep = max(1, int(round(fps / 2.0)))
    seq = _read_seq(cap, t_ms, 6, step_frames=fstep, max_w=1280)
    if len(seq) < 2:
        return 0.0, 0
    crops = [_crop_rgb(f, crop) for f in seq]
    dxs = []
    for a, b in zip(crops, crops[1:]):
        if a.shape != b.shape or a.size == 0:
            continue
        ga, gb = _hl_drop(a), _hl_drop(b)
        W = gb.shape[1]
        Tw = max(24, W // 4)
        if Tw >= W - 8:
            continue
        res = cv2.matchTemplate(np.ascontiguousarray(ga),
                                np.ascontiguousarray(gb[:, :Tw]),
                                cv2.TM_CCOEFF_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(res)
        p = int(loc[0])
        if mx < 0.55 or p >= W - Tw:
            continue
        dxs.append(p)
    if len(dxs) < 2:
        return 0.0, len(dxs)
    pos = [m for m in dxs if m > 3]
    if len(pos) < 0.5 * len(dxs):
        return 0.0, len(dxs)
    return float(np.median(pos)) * 2.0, len(dxs)


def _simulate_kept(crops, thr, band_half_width=90, min_band_pixels=20, target_tolerance=48):
    """用抽取器的真实去重逻辑，在取样帧上模拟一遍，返回"预计保留张数"。

    与 extract_unique_crops 的做法保持一致：prepare_comparison_frame 预处理后，
    与最近一张已保留帧做 masked_diff_ratio，差异 <= thr 判为重复。这样界面上
    显示的"预计约 N 张"才是可信的，而不是拍脑袋估算。
    """
    try:
        from PIL import Image
        from tab_extractor import prepare_comparison_frame, masked_diff_ratio
    except Exception:
        return None
    recent = []
    kept = 0
    for i, c in enumerate(crops):
        if c is None or c.size == 0:
            continue
        try:
            cur = prepare_comparison_frame(
                Image.fromarray(c), time_sec=float(i),
                min_band_pixels=min_band_pixels, target_tolerance=target_tolerance)
        except Exception:
            continue
        dup = False
        for prev in recent[-1:]:
            try:
                d = masked_diff_ratio(prev, cur, band_half_width=band_half_width)[0]
            except Exception:
                continue
            if d <= thr:
                dup = True
                break
        if not dup:
            kept += 1
            recent.append(cur)
    return kept


def _prep_for_diff(crops):
    """把框内帧转成抽取器用的对比帧（含播放高亮定位），用于算"真实帧差"。"""
    try:
        from PIL import Image
        from tab_extractor import prepare_comparison_frame
    except Exception:
        return None
    out = []
    for i, c in enumerate(crops):
        if c is None or getattr(c, "size", 0) == 0:
            out.append(None)
            continue
        try:
            out.append(prepare_comparison_frame(
                Image.fromarray(c), time_sec=float(i),
                min_band_pixels=20, target_tolerance=48))
        except Exception:
            out.append(None)
    return out


def _masked_diffs(preps):
    """相邻 1s 帧的真实差异序列（与抽取器去重同一个口径）。"""
    if not preps:
        return None
    try:
        from tab_extractor import masked_diff_ratio
    except Exception:
        return None
    ds = []
    for a, b in zip(preps, preps[1:]):
        if a is None or b is None:
            continue
        try:
            ds.append(float(masked_diff_ratio(a, b, band_half_width=90)[0]))
        except Exception:
            continue
    return ds


def _big_window_jumps(path, crop, start_sec=0.0, end_sec=None,
                      n_samples=40, hold=2.5):
    """大窗口谱型兜底判据（v3.12.4）。

    对视频均匀取 n_samples 个点，每点比较相隔 hold 秒的两帧（限定谱面
    候选带 = 画面上部 45%，谱面几乎总在上半部、实拍在下半部），算
    「墨迹差分比」= 异或墨迹面积 / 原墨迹面积。翻页谱的换页瞬间整页内容
    更换，差分比必然 >0.45；滚动谱内容连续滚动、永远保留部分重叠，实测
    上限 ~0.3。返回差分比 >0.45 的采样点数（无法判定时返回 None）。
    """
    try:
        info = video_info(path)
        if not info["ok"]:
            return None
        fps = info["fps"] or 25.0
        dur = info["duration"] or 0.0
        if dur <= 4:
            return None
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            return None
        ratios = []
        try:
            fh = info["height"] or 0
            band_top, band_bottom = 0, max(1, int(fh * 0.45))
            # 顺序读一遍（禁用随机 seek：exe 的 OpenCV 后端对随机 seek 的帧
            # 定位不可靠，实测同一视频 seek 版 40 样本一个翻页都抓不到）。
            # 每隔 sample_every 帧取一帧存为 pending，与 hold 后的当前帧比较。
            hold_frames = max(1, int(hold * fps))
            sample_every = max(hold_frames + 1, int(dur * fps / max(1, n_samples)))
            pending = None
            pending_idx = -10 ** 9
            idx = 0
            while len(ratios) < n_samples:
                ok, fr = cap.read()
                if not ok:
                    break
                if pending is not None and idx - pending_idx == hold_frames:
                    if crop:
                        x0 = int((crop.get("x_start", 0.0)) * fr.shape[1])
                        x1 = int((crop.get("x_end", 1.0)) * fr.shape[1])
                        y0 = int((crop.get("y_start", 0.0)) * fr.shape[0])
                        y1 = int((crop.get("y_end", 1.0)) * fr.shape[0])
                        pa = pending[y0:y1, x0:x1]
                        pb = fr[y0:y1, x0:x1]
                    else:
                        pa, pb = pending, fr
                    pa = pa[band_top:band_bottom] if pa.shape[0] > band_bottom else pa
                    pb = pb[band_top:band_bottom] if pb.shape[0] > band_bottom else pb
                    if pa.size and pb.size and pa.shape == pb.shape:
                        ia = cv2.cvtColor(pa, cv2.COLOR_BGR2GRAY) < 140
                        ib = cv2.cvtColor(pb, cv2.COLOR_BGR2GRAY) < 140
                        ratios.append(float((ia ^ ib).sum()) / max(1, int(ia.sum())))
                    pending = None
                if pending is None and idx % sample_every == 0:
                    pending = fr
                    pending_idx = idx
                idx += 1
        finally:
            cap.release()
        if len(ratios) < 10:
            return None
        return int(sum(1 for r in ratios if r > 0.45))
    except Exception:
        return None


def recommend_on_crop(path, crop, start_sec=0.0, end_sec=None, max_frames=60):
    """**给定用户已经框好的谱区**，只推荐：翻页/滚动、采样间隔、差异阈值。

    不再做谱条定位（定位交给用户手动），因此不会覆盖裁剪框。

    判据（全部基于框内的实测帧差，不依赖整帧版式）：
      · 在框内按 1s 步长取 ~90 帧，算相邻帧 1-NCC 差异。
      · `hi` = 明显变化(>0.4%)的步占比。
          - 翻页谱：绝大多数帧是同一页 → hi 低，且存在少数大跳变(p90 高)。
          - 滚动谱：每一步都在变 → hi 高（快滚时连 p10 都很大）。
      · 阈值：滚动取帧差 p25（贴着"同页噪声上沿"，保留绝大多数有效帧）；
              翻页取 p90×0.45（落在噪声与换页之间），并夹在 0.008~0.04。
      · 采样步长：滚动按框内横向推进速度算（每步 ≤0.45 屏宽）；翻页固定 1.0s。
    """
    info = video_info(path)
    if not info["ok"]:
        return dict(ok=False, mode="none", confidence=0.0,
                    notes=["打不开这个视频：当前解码器不支持它的编码。"])
    dur = info["duration"] or 0.0
    fps = info["fps"] or 25.0
    t0 = max(0.0, float(start_sec or 0.0))
    t1 = min(dur, float(end_sec)) if end_sec else dur
    span = max(1.0, t1 - t0)

    # 取样窗口：尽量取中间一段（避开片头静止），覆盖 max_frames 秒。
    # **别再往下砍帧数**：实测 30 帧只要 2.4s（60 帧 5.1s），但 p90 抖得厉害
    # （同一支视频阈值能从 0.0439 跳到 0.0060），准确率得不偿失。
    try:
        max_frames = max(20, int(max_frames))
    except Exception:
        max_frames = 60
    probe_span = min(span, float(max_frames) + 1.0)
    s0 = t0 + min(span * 0.15, max(0.0, (span - probe_span) * 0.5))
    cap = cv2.VideoCapture(str(path))
    try:
        seq = _read_seq(cap, s0 * 1000.0, max_frames,
                        step_frames=max(1, int(round(fps * 1.0))), max_w=1280)
        if len(seq) < 10:
            return dict(ok=False, mode="none", confidence=0.0,
                        notes=["取样帧太少（%d 帧），无法可靠推荐，请缩短区间重试。" % len(seq)])
        crops = [_crop_rgb(f, crop) for f in seq]
        # 用抽取器同口径（去高亮 + 归一化）算相邻 1s 帧差：这才是"两张图到底差多少"
        preps = _prep_for_diff(crops)
        ds_raw = _masked_diffs(preps) if preps else None
        if not ds_raw or len(ds_raw) < 8:
            # 相邻 1s 帧差几乎为零：可能是静止画面，也可能是「低清/高亮干扰」
            # 让旧判据失效（实测 jAki 640×360：1s 帧差全 <0.002，旧判据直接
            # mode=none）。改用「2.5s 大窗差分比」兜底判谱型（v3.12.4 实测：
            # 翻页谱的换页瞬间差分比 >0.45 且采样能命中；滚动谱内容连续、
            # 差分比上限 ~0.3）。只判谱型，采样/阈值参数维持默认。
            # 检出 0 个大跳变时也能给出「滚动谱」的倾向（0.45 阈值下滚动谱
            # 实测恒为 0），置信度低、仅作提示。
            big = _big_window_jumps(path, crop, start_sec=start_sec, end_sec=end_sec)
            if big is not None:
                if big >= 1:
                    return dict(ok=True, info=info,
                                crop=dict(x_start=float(crop.get("x_start", 0.0)),
                                          y_start=float(crop.get("y_start", 0.0)),
                                          x_end=float(crop.get("x_end", 1.0)),
                                          y_end=float(crop.get("y_end", 1.0))),
                                crop_from_user=True, mode="flip", invert=False,
                                sample_every=1.0, diff_threshold=0.03,
                                start_sec=0.0, stitch=False, px_per_sec=0.0,
                                confidence=0.62,
                                notes=["框内 1 秒帧差几乎为零，但 2.5 秒窗口下检出 %d 个整页更换"
                                       "（差分比 >0.45）：判定为**翻页谱**。" % big],
                                predicted_kept=None, sampled=0,
                                hi_ratio=0.0, p50=0.0, timing={})
                return dict(ok=True, info=info,
                            crop=dict(x_start=float(crop.get("x_start", 0.0)),
                                      y_start=float(crop.get("y_start", 0.0)),
                                      x_end=float(crop.get("x_end", 1.0)),
                                      y_end=float(crop.get("y_end", 1.0))),
                            crop_from_user=True, mode="scroll", invert=False,
                            sample_every=1.0, diff_threshold=0.03,
                            start_sec=0.0, stitch=True, px_per_sec=0.0,
                            confidence=0.55,
                            notes=["框内 1 秒帧差几乎为零、2.5 秒窗口也没有整页更换"
                                   "（内容连续）：判定为**滚动谱**。"],
                            predicted_kept=None, sampled=0,
                            hi_ratio=0.0, p50=0.0, timing={})
            return dict(ok=False, mode="none", confidence=0.0,
                        notes=["框内画面几乎没有变化（%d 组），可能是空框、静止画面或纯色区域。"
                               % (len(ds_raw) if ds_raw else 0)])
        ds = np.asarray(ds_raw, dtype=np.float64)
        noise = float(np.percentile(ds, 10))
        p25 = float(np.percentile(ds, 25))
        p50 = float(np.percentile(ds, 50))
        p90 = float(np.percentile(ds, 90))
        hi = float(np.mean(ds > 0.004))
        static_frac = float(np.mean(ds < 0.002))
        jump_frac = float(np.mean(ds > 0.02))
        pxps = 0.0

        notes = []
        # ── 判定版式（只影响给用户看的说明，参数由下面两条实测公式决定）──
        # v3.12.4：框里混着大块实拍画面时（谱面只占上半），实拍的连续变化会把
        # 1s 帧差顶得很高 → 主判据把翻页谱误判成 scroll（实测 jAki 640×360 全框：
        # hi=1.0、p50=3.6%，全部来自下部实拍）。翻页的「整页更换」是强证据——
        # 2.5 秒窗口只要检出 ≥1 个差分比 >0.45 的采样点，就优先改判 flip；
        # 真滚动谱实测该值为 0（内容连续、永远部分重叠）。
        big = _big_window_jumps(path, crop, start_sec=start_sec, end_sec=end_sec)
        if static_frac >= 0.80 and jump_frac < 0.05:
            mode = "static"
            notes.append("框内 %.0f%% 的相邻帧几乎完全一样（中位帧差 %.2f%%）：判定为**静止谱面**"
                         "（多半只有播放高亮/光标在动）。" % (static_frac * 100, p50 * 100))
        elif big is not None and big >= 1:
            # 检出整页更换（差分比>0.45，前后内容几乎不重叠）是翻页的强证据；
            # 真滚动谱实测 big=0（连续滚动总有重叠），不存在误触发的可能。
            # 框里混着大块实拍画面时 1s 帧差会被实拍推得很高（jump_frac 高），
            # 不能用 jump_frac 守门——那正是要纠正的误判场景。
            mode = "flip"
            notes.append("框内 2.5 秒窗口下检出 %d 个整页更换（差分比 >0.45，内容不重叠）："
                         "判定为**翻页谱**（框内实拍画面的连续变化曾把它误判成滚动）。" % big)
        elif jump_frac >= 0.05 and p50 < 0.012:
            mode = "flip"
            notes.append("框内 %.0f%% 的相邻帧几乎不变、%.0f%% 的帧整段跳变：判定为**翻页/跳进式谱**。"
                         % (static_frac * 100, jump_frac * 100))
        else:
            mode = "scroll"
            notes.append("框内内容连续推进（1 秒帧差中位 %.1f%%、90 分位 %.1f%%）：判定为**滚动谱**。"
                         % (p50 * 100, p90 * 100))

        # ── 采样步长：1 秒为基准；连 1 秒都在剧烈变（中位 ≥3%）就加密到 0.5 秒 ──
        step = 0.5 if p50 >= 0.03 else 1.0
        # ── 差异阈值：本视频"典型一秒变化量"的一半，夹在 0.6%~5% ──
        #    含义：相邻两张导出图之间新增约这个比例的内容——既不重复、也不漏。
        thr = float(min(max(p90 * 0.5, 0.006), 0.05))
        notes.append("采样 %.1f 秒、差异阈值 %.3f：相邻两张图之间大约新增 %.1f%% 内容，"
                     "既不会几十张几乎一样，也不会跳过整段谱。"
                     % (step, thr, thr * 100))
        if mode == "static":
            notes.append("静止谱面按此阈值会把「只有高亮移动」的帧合并，一页只留一张。")

        # 用抽取器真实去重逻辑模拟，得到可信的"预计保留张数"；过少再降阈值兜底。
        k = max(1, int(round(step / max(1e-6, 1.0))))
        sim = [crops[i] for i in range(0, len(crops), k)]
        pred = _simulate_kept(sim, thr)
        if pred is None:
            pred = int(np.sum(ds > thr)) + 1
        if pred < 2 and thr > 0.0006:
            thr2 = 0.0006
            pred2 = _simulate_kept(sim, thr2)
            if pred2 is not None and pred2 > pred:
                thr, pred = thr2, pred2
                notes.append("预计过少，阈值下调到 0.0006 重估（约 %d 张）。" % pred)
        # 取样只覆盖 probe_span 秒，按整个区间等比放大，给出的「预计张数」才对得上全片。
        # 实测 6 支：不换算普遍少报 15~55%，换算后误差落在 ±20% 内。
        try:
            pred = max(1, int(round(pred * max(1.0, span / max(1.0, probe_span)))))
        except Exception:
            pass
        # 反色建议：取中间帧框内灰度中位数
        mid = crops[len(crops) // 2]
        invert = bool(mid.size) and float(np.median(_hl_drop(mid))) < 110
        if invert:
            notes.append("框内底色偏暗（中位灰度 %.0f）：深底浅字，导出时建议开反色。"
                         % float(np.median(_hl_drop(mid))))

        if mode == "flip" and big is not None and big >= 1:
            # 大跳变改判分支：翻转证据强（检出即翻页），置信度只看检出次数
            conf = 0.62 + 0.08 * min(2.0, float(big))
        elif mode != "flip":
            conf = 0.55 + 0.35 * min(1.0, abs(hi - 0.30) / 0.30)
        else:
            conf = 0.55 + 0.35 * min(1.0, (0.30 - hi) / 0.30)
        conf = round(min(0.98, conf), 2)
        crop_out = dict(x_start=float(crop.get("x_start", 0.0)),
                        y_start=float(crop.get("y_start", 0.0)),
                        x_end=float(crop.get("x_end", 1.0)),
                        y_end=float(crop.get("y_end", 1.0)))
        return dict(ok=True, info=info, crop=crop_out, crop_from_user=True,
                    mode=mode, invert=invert,
                    sample_every=round(step, 2), diff_threshold=round(thr, 4),
                    start_sec=0.0, stitch=(mode == "scroll"),
                    px_per_sec=round(pxps, 1),
                    confidence=conf, notes=notes,
                    predicted_kept=pred, sampled=int(len(ds)),
                    hi_ratio=round(hi, 3), p50=round(p50, 4),
                    timing={})
    finally:
        try:
            cap.release()
        except Exception:
            pass


def probe(path, start_sec=0.0, end_sec=None, max_seconds=None, crop=None):
    """体检一个视频，返回推荐设置（可直接填进第 2 步）。

    若传入 `crop`（用户手动框好的谱区），则**只在框内**推荐采样/阈值，
    不做谱条定位、也不会改动裁剪框。
    """
    if crop:
        return recommend_on_crop(path, crop, start_sec=start_sec, end_sec=end_sec)
    """体检一个视频，返回推荐设置（可直接填进第 2 步）。

    返回 dict 关键字段：
      crop           dict(x_start,y_start,x_end,y_end) 相对整帧 0~1
      mode           'flip' | 'scroll' | 'none'
      invert         深底浅字 → True
      sample_every   采样步长（秒，>=0.5）
      diff_threshold 相邻帧差异阈值
      start_sec      建议开始时间
      stitch         是否建议开「自动裁剪/拼接」
      confidence     0~1
      notes          人话理由（都带数字，可核对）
    """
    import time as _time
    tick = _time.time()
    timing = {}

    info = video_info(path)
    if not info["ok"]:
        return dict(ok=False, mode="none", confidence=0.0, timing=timing,
                    notes=["打不开这个视频：当前解码器不支持它的编码。"])

    fw, fh = info["width"], info["height"]
    # 统一在「宽度 <=1280」的工作坐标系里算，最后按同一比例换回 0~1。
    pw = min(1280, fw)
    k = pw / float(max(1, fw))
    wh = max(1, int(round(fh * k)))

    dur = info["duration"] or 0.0
    t0 = max(0.0, start_sec or 0.0)
    t1 = dur if not end_sec else (min(dur, end_sec) if dur else end_sec)
    span = max(0.5, (t1 - t0))
    if max_seconds:
        span = min(span, max_seconds)

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return dict(ok=False, mode="none", confidence=0.0, timing=timing,
                    notes=["打不开这个视频：当前解码器不支持它的编码。"])
    notes = []
    try:
        # ── 1) 谱条在哪 ─────────────────────────────────────────
        # 这个容器上 cv2 随机定位极贵（实测 1080p 每次 seek 约 3.3 秒，
        # 与目标时间无关，是解码器在关键帧重解）。所以只取 3 帧，
        # 8 个候选区改用同一批帧来判断 —— 24 次 seek 压到 3 次。
        scans = []
        for frac in (0.30, 0.60, 0.85):
            rgb = _grab(cap, (t0 + span * frac) * 1000.0, max_w=pw)
            if rgb is not None:
                scans.append(_hl_drop(rgb))
        timing["scan_s"] = round(_time.time() - tick, 2)
        if not scans:
            return dict(ok=False, mode="none", confidence=0.0, info=info,
                        timing=timing, notes=["读不出画面帧（解码失败）。"])

        runs = [r for r in (_strip_run(_ink_profile(g), wh) for g in scans) if r]
        strip = False
        y0, y1 = 0, wh
        if len(runs) >= 2:
            # 至少两帧给出相近的块才算数（防止某一帧的片头/转场骗过去）
            a = max(r[0] for r in runs)
            b = min(r[1] for r in runs)
            if b - a > max(12, int(0.04 * wh)):
                y0, y1, strip = a, b, True
            else:
                only = max(runs, key=lambda r: r[2])
                y0, y1, strip = only[0], only[1], True
        elif len(runs) == 1:
            y0, y1, strip = runs[0][0], runs[0][1], True

        band_hits, acs, meds = 0, [], []
        if strip:
            y0 = max(0, y0 - 4)
            y1 = min(wh, y1 + 4)
            notes.append("谱条位置：画面 %d%%~%d%% 高的横向带（墨迹连续块，"
                         "%d/%d 帧一致）。" % (round(y0 * 100.0 / wh),
                                               round(y1 * 100.0 / wh),
                                               len(runs), len(scans)))
        else:
            notes.append("没有找到占主导的横向谱条：按**整屏谱**处理。")

        # 在候选带里确认"真的有谱线"（自相关判据），顺便收紧上下边界
        for g in scans:
            bands, gp = detect_staff_bands(g[y0:y1, :])
            good = _good_bands(bands)
            meds.append(float(np.median(gp)))
            if good:
                band_hits += 1
                acs.extend(b["ac"] for b in good)
        timing["bands_s"] = round(_time.time() - tick, 2)

        has_score = band_hits >= max(1, len(scans) - 1)
        if has_score:
            bands, _gp = detect_staff_bands(scans[len(scans) // 2][y0:y1, :])
            good = _merge_bands(_good_bands(bands))
            if good:
                gap = max(b["gap"] for b in good)
                nd = max(2, int(round(gap * 0.8)))
                y0 = max(0, y0 + min(b["y0"] for b in good) - nd)
                y1 = min(wh, y0 + max(b["y1"] for b in good) + nd)
                notes.append("谱线校验：%d 组谱表（自相关 %.2f~%.2f），已按谱线收紧边界。"
                             % (len(good), min(b["ac"] for b in good),
                                max(b["ac"] for b in good)))
        else:
            notes.append("谱线校验未通过（自相关峰值不足）：该视频可能没有可读谱面，"
                         "或谱线对比度太低。请手动拖框再试。")

        crop = dict(x_start=0.0, y_start=round(y0 / float(wh), 4),
                    x_end=1.0, y_end=round(y1 / float(wh), 4))
        invert = bool(meds) and float(np.mean(meds)) < 110
        if invert:
            notes.append("谱区底色偏暗（灰度中位 %.0f）：深底浅字，导出时建议开反色。"
                         % float(np.mean(meds)))

        if not has_score:
            return dict(ok=True, info=info, crop=crop, mode="none", invert=invert,
                        sample_every=1.0, diff_threshold=0.01, start_sec=0.0,
                        stitch=False, coefficient_horizontal=0.7,
                        coefficient_vertical=0.8, bands=[], confidence=0.05,
                        notes=notes, timing=timing)

        # ── 2) 翻页 or 滚动 ─────────────────────────────────────
        probe_fps = 2.0
        fstep = max(1, int(round((info["fps"] or 25.0) / probe_fps)))
        dxs, diffs = [], []
        for off in (0.10, 0.45, 0.80):
            seq = []
            for rgb in _read_seq(cap, (t0 + span * off) * 1000.0, 6, fstep, max_w=pw):
                seq.append(_hl_drop(rgb)[y0:y1, :])
            for a, b in zip(seq, seq[1:]):
                if a.shape != b.shape or a.size == 0:
                    continue
                diffs.append(1.0 - _ncc(_key(a), _key(b)))
                W = b.shape[1]
                Tw = max(24, W // 4)
                if Tw >= W - 8:
                    continue
                res = cv2.matchTemplate(np.ascontiguousarray(a),
                                        np.ascontiguousarray(b[:, :Tw]),
                                        cv2.TM_CCOEFF_NORMED)
                _, mx, _, loc = cv2.minMaxLoc(res)
                p = int(loc[0])
                if mx < 0.55 or p >= W - Tw:
                    continue
                dxs.append(p)
        timing["mode_s"] = round(_time.time() - tick, 2)

        mode, pxps = "flip", 0.0
        if len(dxs) >= 3:
            pos = sum(1 for m in dxs if m > 3)
            still = len(dxs) - pos
            if pos >= 0.5 * len(dxs):
                mode = "scroll"
                pxps = float(np.median([m for m in dxs if m > 3])) * probe_fps / k
                notes.append("谱面持续横向推进（中位 %.0f px/秒，%d/%d 步同向）："
                             "判定为**滚动谱**。" % (pxps, pos, len(dxs)))
            else:
                notes.append("谱面位置基本不动（%d/%d 步无位移）：判定为**翻页谱**。"
                             % (still, len(dxs)))
        else:
            notes.append("位移样本不足（%d 组），按**翻页谱**处理。" % len(dxs))

        # ── 3) 采样步长 & 差异阈值 ───────────────────────────────
        if mode == "scroll" and pxps > 0:
            need = pxps / max(1.0, 0.45 * fw)          # 每步推进 <=0.45 屏宽
            raw = 1.0 / max(0.2, need * 1.15)
            if raw < 0.5:
                notes.append("推进偏快：0.5s 一步仍可能漏内容，"
                             "建议把时间轴截短、分两段导出。")
            step = max(0.5, min(2.0, raw))
            notes.append("按推进速度推荐采样步长 %.1fs。" % step)
        else:
            step = 1.0
            notes.append("翻页谱推荐采样步长 1.0s（默认 2s 容易踩空一次快速换页）。")

        if diffs:
            # 取 p25 当"同页噪声底"：中位/P90 都会被"这一页刚好翻页"的样本污染
            # （实测 jAki 中位 0.0079 → 定出 0.047 的阈值会漏掉真实换页）
            base = float(np.percentile(diffs, 25))
            thr = round(max(0.008, min(0.03, max(base * 6.0, 0.01))), 4)
            notes.append("同页噪声底（p25）%.4f → 差异阈值推荐 %.4f。" % (base, thr))
        else:
            thr = 0.01

        # ── 4) 片头静止 ─────────────────────────────────────────
        start_rec = 0.0
        head = [_hl_drop(r) for r in
                _read_seq(cap, (t0 + span * 0.01) * 1000.0, 4,
                          max(1, int(round((info["fps"] or 25.0) * 0.5))), max_w=pw)]
        if len(head) >= 3:
            hd = max(1.0 - _ncc(_key(x), _key(head[0])) for x in head[1:])
            if hd < 0.004 and span > 20:
                start_rec = round(span * 0.04, 1)
                notes.append("开头画面前后几乎不动（差异 %.3f）：像片头/logo，"
                             "建议从 %.1fs 开始，避免同一页被截两遍。"
                             % (hd, start_rec))
        timing["total_s"] = round(_time.time() - tick, 2)

        stitch = mode == "scroll"
        if stitch:
            notes.append("滚动谱：建议开「自动裁剪/拼接」，让相邻截图的重复小节自动对齐。")

        conf = min(1.0, 0.30 + 0.10 * len(acs) + 0.05 * band_hits)
        if strip:
            conf = min(1.0, conf + 0.15)
        if mode == "scroll":
            conf = min(1.0, conf + 0.10)
        return dict(ok=True, info=info, crop=crop, mode=mode, invert=invert,
                    sample_every=round(step, 2), diff_threshold=thr,
                    start_sec=start_rec, stitch=stitch,
                    coefficient_horizontal=0.7, coefficient_vertical=0.8,
                    px_per_sec=round(pxps, 1), bands=bands if has_score else [],
                    confidence=round(conf, 2), notes=notes, timing=timing)
    finally:
        try:
            cap.release()
        except Exception:
            pass

