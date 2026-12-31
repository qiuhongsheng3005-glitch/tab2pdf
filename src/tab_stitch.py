# -*- coding: utf-8 -*-
"""整首歌「拼成一条长谱 → 按真实小节线切成等宽小节」的算法。

为什么必须这么做（而不是逐屏切）：

    这个视频的谱是**一整条横向长谱**，窗口每 ~1249px 往右推一次，窗口本身
    1920px 宽 —— 相邻两屏重叠 670px。也就是说每一个「屏」的左右边缘都落在
    **小节中间**，逐屏按小节线切，首尾必然是半个小节，于是导出图里一个小节
    被劈成两张、排版还豁牙。

    拼接成长谱之后，“半截”自然消失：同一个被测到的半小节在两张窗里各占一半，
    拼起来就是一整个小节。再按小节线切，每一张都正好是一个完整小节。

另外三件“脏东西”也在这一步洗掉：
    · 当前小节的黄色高亮 —— 每列背景归一化（flatten_band）
    · 未演奏部分的灰色蒙版 —— 同上
    · 跟随播放的青色竖线 —— 只认“有彩色的细竖线”，并且**挖洞**而不是涂白

第三点踩过一次坑，记在这里免得重犯：

    v3.10 是把检测到的播放线那几列**直接涂成 255**。可那一列底下压着真实的
    六线谱横线和小节线；涂白之后，叠合时又是 `np.maximum` 取最亮的一层，
    白（255）永远赢过灰（205）—— 于是长谱上每隔一段就出现一条 6px 的白色
    竖缝，谱线被打断，肉眼一看就是“拼接没对齐”。

    现在改成：播放线那几列只记为 `hole`，叠合时**跳过这些像素**（不当候选），
    让另一屏在同一个 x 上的真实内容顶上来。实在只有一屏覆盖的位置，再用
    相邻列补一下（横线是水平的，邻列基本就是正确答案）。

对外暴露：clean_band / clean_band_ex / stitch / find_barlines / cut_cells / row_header。
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

# 背景归一化后的目标白（不是 255：留一点余量，二值化时不会把浅灰谱线吃掉）
_BG = 246.0

#: 每行行首补的谱号宽度（px，长谱原始尺度）。实测 G 谱号 + 4/4 约 62px，
#: 再带上一点谱号前的留白，取 84。
HEADER_W = 84


# ---------------------------------------------------------------- 清洗

def _playhead_columns(rgb: np.ndarray) -> Optional[np.ndarray]:
    """找出跟随播放的那条竖线所在的列。返回布尔掩码 (W,) 或 None。

    只认「**有彩色的细竖线**」，两条判据缺一不可：
      · 彩色：青/绿线的 R 与 G/B 差 20~80，而谱线、符干、小节线全是纯灰（差≈0）。
        黄色高亮也是彩色，所以还要看宽度 —— 它宽几十上百列，细线只有 2~8 列；
      · 非纯黑：真音符最暗到 30 以下，播放线底色亮，最暗也有 110 以上。
    """
    a = rgb.astype(np.int16)
    chroma = a.max(axis=2) - a.min(axis=2)
    gray = a.mean(axis=2)
    colored = ((chroma > 14) & (gray < 240)).mean(axis=0)
    cand = colored > 0.55

    mask = np.zeros(cand.shape, dtype=bool)
    i, n = 0, int(cand.shape[0])
    while i < n:
        if not cand[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and cand[j + 1]:
            j += 1
        if j - i <= 8:                      # 细线才动；宽块是黄色高亮，不能碰
            mask[i:j + 1] = True
        i = j + 1
    return mask if mask.any() else None


def _fill_columns(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """把 mask 命中的列用旁边一列的内容顶上（只为算背景，最后会被 hole 忽略）。"""
    out = rgb
    n = int(mask.shape[0])
    i = 0
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and mask[j + 1]:
            j += 1
        src = i - 8 if i - 8 >= 0 and not mask[i - 8] else (j + 8 if j + 8 < n else -1)
        if 0 <= src < n:
            out[:, i:j + 1] = out[:, src:src + 1]
        i = j + 1
    return out


def clean_band_ex(image: Image.Image, remove_playhead: bool = True
                  ) -> Tuple[Image.Image, Optional[np.ndarray]]:
    """清洗一屏谱条。返回 (白底黑字的图, 播放线空洞掩码 HxW 或 None)。

    逐列背景归一化：一列里绝大多数像素是空白，取 85 分位当这列的“白”，
    再把它拉到 246。黄底(≈240)和灰蒙版(≈215)都会被拉回白，而黑色音符
    （远低于背景）保留。对「深底浅字」的谱同样成立，只是方向相反。
    """
    rgb_img = image.convert("RGB")
    rgb = np.asarray(rgb_img, dtype=np.uint8)
    if rgb.ndim != 3 or rgb.shape[1] < 32 or rgb.shape[0] < 16:
        return rgb_img, None

    hole = None
    if remove_playhead:
        mask = _playhead_columns(rgb)
        if mask is not None:
            rgb = _fill_columns(rgb.copy(), mask)
            hole = np.repeat(mask[None, :], rgb.shape[0], axis=0)

    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    bg = np.percentile(g, 85, axis=0, keepdims=True)
    # 沿 x 平滑：避免把某条 1~2px 的竖线本身当成背景（会把线加深）
    bg = cv2.GaussianBlur(np.ascontiguousarray(bg.T), (1, 31), 0).T
    out = np.clip(g * (_BG / np.maximum(bg, 1.0)), 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="L").convert("RGB"), hole


def clean_band(image: Image.Image, remove_playhead: bool = True) -> Image.Image:
    """向后兼容的简版：只要图，不要空洞掩码。"""
    return clean_band_ex(image, remove_playhead)[0]


# ---------------------------------------------------------------- 拼接

def _mean_abs(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a.astype(np.int16) - b.astype(np.int16))) / 255.0)


def _best_shift(a: np.ndarray, b: np.ndarray, lo: int = 0, hi: Optional[int] = None,
                tw_frac: float = 0.3) -> Tuple[int, float]:
    """b 相对 a 的左移量 d（b(x) = a(x + d)）与匹配分。"""
    h, w = a.shape
    tw = max(160, int(w * tw_frac))
    tpl = np.ascontiguousarray(b[:, :tw])
    res = cv2.matchTemplate(np.ascontiguousarray(a), tpl, cv2.TM_CCOEFF_NORMED)
    v = np.squeeze(res)
    if v.ndim != 1:
        v = v.max(axis=0)
    n = w - tw + 1
    v = v[:n]
    lo = max(0, lo)
    hi = n - 1 if hi is None else min(n - 1, hi)
    if hi < lo:
        return 0, -1.0
    k = int(np.argmax(v[lo:hi + 1])) + lo
    return k, float(v[k])


def _harmonize(bands: Sequence[np.ndarray],
               holes: Optional[Sequence[Optional[np.ndarray]]]):
    """把尺寸不一致的谱条拉到统一尺寸。

    同一视频抓出来的截图尺寸本该完全一样，但只要用户混进一张别处来的图
    （上传的截图、不同分辨率的一次捕捉），宽度就会差几十像素。叠合用的是
    `np.maximum(canvas[:, seg], img)`，尺寸一不同就直接抛
    「operands could not be broadcast together with shapes (295,1258) (295,1293)」
    ——用户看到的就是这句英文，完全不知道该怎么办。

    这里按「出现最多的尺寸」当基准：差得不多（≤12%）就等比缩放对齐，
    差太多就当废图丢掉并计数，宁可少一屏也不让整条长谱拼歪。
    """
    from collections import Counter

    sizes = Counter(tuple(b.shape) for b in bands)
    (th, tw), _n = sizes.most_common(1)[0]
    out_b: List[np.ndarray] = []
    out_h: List[Optional[np.ndarray]] = []
    resized = dropped = 0
    for i, b in enumerate(bands):
        hole = holes[i] if holes else None
        if b.shape == (th, tw):
            out_b.append(b)
            out_h.append(hole)
            continue
        bh, bw = b.shape
        if abs(bw - tw) > 0.12 * tw or abs(bh - th) > 0.12 * th:
            dropped += 1
            continue
        nb = cv2.resize(np.ascontiguousarray(b), (tw, th), interpolation=cv2.INTER_AREA)
        if hole is not None:
            hole = cv2.resize((hole.astype(np.uint8) * 255), (tw, th),
                              interpolation=cv2.INTER_NEAREST) > 127
        out_b.append(nb)
        out_h.append(hole)
        resized += 1
    return out_b, out_h, resized, dropped


def stitch(bands: Sequence[np.ndarray],
           holes: Optional[Sequence[Optional[np.ndarray]]] = None,
           progress=None) -> Tuple[np.ndarray, dict]:
    """把按时间排好的谱条拼成一条长图。

    `holes` 与 `bands` 一一对应，True 的像素**不参与**叠合（那是播放线挖的洞，
    等别的屏来补）。返回 (长图 gray, 统计)。
    """
    if not bands:
        raise ValueError("没有可拼接的谱条")

    bands, holes, resized, dropped = _harmonize(bands, holes)
    if len(bands) < 2:
        raise ValueError("截图尺寸差别太大（宽/高相差超过 12%%），只有 %d 屏能用。"
                         "请确认这些截图来自同一个视频、同一分辨率。" % len(bands))

    h, w = bands[0].shape
    stats = {"bands": len(bands), "advances": 0, "step": 0, "overlap": w,
             "skipped": 0, "resized": resized, "dropped": dropped, "seams": []}

    # 第一轮：裸匹配，取「步长中位数」当作先验。整页跳的谱每次前进量基本相同，
    # 而重复乐句会让 minMaxLoc 在别处给出同样 1.00 的分，必须靠先验压住。
    raw: List[int] = []
    for i in range(1, len(bands)):
        a, b = bands[i - 1], bands[i]
        if _mean_abs(a, b) < 0.004:
            raw.append(0)
            continue
        d, s = _best_shift(a, b)
        raw.append(d if s > 0.80 else 0)
    nz = [d for d in raw if d > 40]
    step = int(np.median(nz)) if nz else 0
    stats["step"] = step

    keep: List[Tuple[int, np.ndarray, Optional[np.ndarray]]] = [(0, bands[0],
                                                                holes[0] if holes else None)]
    ref = bands[0]
    cur = 0
    for i in range(1, len(bands)):
        b = bands[i]
        hole = holes[i] if holes else None
        if _mean_abs(ref, b) < 0.004:          # 没动：叠在同一位置（帮 max 去高亮）
            keep.append((cur, b, hole))
            continue
        if step > 40:
            d, s = _best_shift(ref, b, max(4, step - 70), step + 70)
            if s < 0.90:
                d0, s0 = _best_shift(ref, b)
                if abs(d0) <= 8:
                    d, s = 0, s0
                elif s0 > 0.96 and abs(d0 - step) > 0.24 * step:
                    # 很可能是过渡帧（滚动动画中间态），拼进去会错位，丢掉
                    stats["skipped"] += 1
                    continue
                else:
                    d, s = d0, s0
        else:
            d, s = _best_shift(ref, b)

        if d <= 8:
            keep.append((cur, b, hole))
            continue
        if step > 40 and abs(d - step) > 0.24 * step:
            stats["skipped"] += 1
            continue
        cur += d
        stats["advances"] += 1
        stats["seams"].append(round(s, 3))
        keep.append((cur, b, hole))
        ref = b
        if progress is not None and i % 20 == 0:
            progress(i, len(bands))

    total = cur + w
    canvas = np.zeros((h, total), np.uint8)
    filled = np.zeros((h, total), dtype=bool)
    for off, img, hole in keep:
        seg = slice(off, off + w)
        tgt = canvas[:, seg]
        if hole is None:
            np.maximum(tgt, img, out=tgt)
            filled[:, seg] = True
        else:
            np.maximum(tgt, np.where(hole, np.uint8(0), img), out=tgt)
            filled[:, seg] |= ~hole
    canvas[~filled] = 255

    # 相邻两屏的“纸白”会差几个灰阶（246/248/250）—— 单看没感觉，并排铺成一行
    # 就成了“一格一格”的接缝，正是「排版不整齐」最扎眼的地方。把接近纸白的像素
    # 统一拉到纯白；谱线实测 200~215、音符更黑，不会被碰到。
    canvas[canvas >= 238] = 255

    if stats["advances"]:
        stats["overlap"] = int(w - np.median([d for d in nz])) if nz else w
        stats["confidence"] = round(float(min(stats["seams"])), 3) if stats["seams"] else 0.0
    else:
        stats["confidence"] = 0.0
    return canvas, stats


# ---------------------------------------------------------------- 小节线

def _line_groups(mask: np.ndarray) -> List[Tuple[int, int]]:
    groups, i = [], 0
    n = len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            groups.append((i, j))
            i = j + 1
        else:
            i += 1
    return groups


def find_staff_range(canvas: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """定位「上面的节奏谱」和「下面的六线谱」两段横线。

    返回 (top_staff_top, top_staff_bottom, tab_top, tab_bottom)；找不到就 None。
    """
    rows = (canvas < 240).mean(axis=1)
    groups = _line_groups(rows > 0.5)
    if len(groups) < 6:
        return None
    staves: List[List[Tuple[int, int]]] = []
    for g in groups:
        if staves and g[0] - staves[-1][-1][1] <= 20:
            staves[-1].append(g)
        else:
            staves.append([g])
    big = [s for s in staves if len(s) >= 4]
    if not big:
        return None
    tab = big[-1]
    top = big[0]
    return (top[0][0], top[-1][1], tab[0][0], tab[-1][1])


def _repair_blank_columns(canvas: np.ndarray, y0: int, y1: int, max_gap: int = 14) -> int:
    """补掉贯穿整条谱带的窄白缝：用左邻列的内容顶上。

    白缝的来源是「某一屏在这一列只有播放线、洞被挖掉后又没有第二屏覆盖」。
    横线是水平的，所以直接抄左邻列几乎就是正确答案；宽度卡在 max_gap 以内，
    免得把真正的小节空白也填了。
    """
    sub = canvas[max(0, y0):y1, :]
    if sub.size == 0:
        return 0
    blank = (sub > 238).all(axis=0)
    n = int(blank.shape[0])
    fixed = 0
    i = 0
    while i < n:
        if not blank[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and blank[j + 1]:
            j += 1
        width = j - i + 1
        # 要求：窄、左边有内容、右边也有内容 —— 才是“被挖断的谱线”
        if width <= max_gap and i - 1 >= 0 and not blank[i - 1] and \
                j + 1 < n and not blank[j + 1]:
            canvas[max(0, y0):y1, i:j + 1] = canvas[max(0, y0):y1, i - 1:i]
            fixed += 1
        i = j + 1
    return fixed


def find_barlines(canvas: np.ndarray) -> Tuple[List[int], float, Optional[Tuple[int, int, int, int]]]:
    """在长谱上找小节线。返回 (位置列表, 小节宽, (上谱顶,上谱底,TAB顶,TAB底))。

    判据（实测标定，v3.11 重做）：
      · `cov > 0.88` —— 竖线**贯穿六线谱整段**（只看 TAB 那一段，别把节奏谱的符干算进来）。
        以前用 0.70，结果音符数字叠成一列（和弦里 "0" 摞 "0"）也能凑到 0.6~0.7，
        被当成小节线，切出来的宽度乱跳。
      · `mn > 110`  —— 该段最暗像素不纯黑。小节线是浅灰(190~215)，音符/符干是纯黑。
      · **组宽 ≤ 5px** —— 小节线是细线；一摞数字有几像素到十几像素宽，靠这条排除。

    另外：**不再用「等分」补漏**。这套谱的小节宽是按内容比例排的 —— 一个只有全休止符
    的空小节实测只有 94px，塞满十六分音符的小节 480px，中位 354px。硬按中位宽等分，
    会把真实存在的大宽小节劈成两半，反而制造“半截小节”。
    真要补，只在**有弱证据**的地方补（见 _weak_line_score）。
    """
    rng = find_staff_range(canvas)
    if rng is None:
        return [], 0.0, None
    top_top, _top_bot, ty0, ty1 = rng

    y0 = max(0, ty0 - 2)
    y1 = min(canvas.shape[0], ty1 + 2)
    tabsub = canvas[y0:y1, :].astype(np.int16)
    cov = (tabsub < 240).mean(axis=0)
    mn = tabsub.min(axis=0)
    flag = (cov > 0.88) & (mn > 110)

    groups = [g for g in _line_groups(flag) if g[1] - g[0] + 1 <= 5]
    merged: List[int] = []
    for a, b in groups:
        p = (a + b) // 2
        if merged and p - merged[-1] <= 8:
            continue
        merged.append(p)
    if len(merged) < 4:
        return merged, 0.0, rng

    d = np.diff(merged)
    d = d[(d > 60) & (d < 900)]
    m = float(np.median(d)) if len(d) else 0.0
    if m <= 0:
        return merged, 0.0, rng

    # 只在「跨度明显大于 1.6 个小节、且中点确实有一条淡线」时补一条 —— 有证据才补。
    out: List[int] = []
    for a, b in zip(merged, merged[1:]):
        out.append(a)
        span = b - a
        k = int(round(span / m))
        if k >= 2 and 1.6 * m < span < (k + 0.4) * m:
            for j in range(1, k):
                x = int(round(a + span * j / k))
                if _weak_line(cov, mn, x, radius=6):
                    out.append(x)
    out.append(merged[-1])
    return out, m, rng


def _weak_line(cov: np.ndarray, mn: np.ndarray, x: int, radius: int = 6) -> bool:
    """在 x±radius 内找一条“淡一点但确实存在”的竖线（用于补漏）。"""
    lo = max(0, x - radius)
    hi = min(len(cov), x + radius + 1)
    if hi <= lo:
        return False
    seg_cov = cov[lo:hi]
    seg_mn = mn[lo:hi]
    ok = (seg_cov > 0.60) & (seg_mn > 110)
    return bool(ok.any())


def row_header(canvas: np.ndarray, bars: List[int], y0: int, y1: int,
               width: int = HEADER_W) -> Optional[Image.Image]:
    """取出长谱最左端那一块「谱号 + 拍号」，供排版时贴到每一行行首。

    正常印刷的六线谱，每一行开头都要有谱号/TAB 记号；只有第一行有的话，
    后面每行都是从半路开始的，一眼就“不像谱”。
    """
    if not bars:
        return None
    start = bars[0]
    if start < 40:
        return None
    w = min(width, start)
    if w < 24:
        return None
    block = canvas[y0:y1, start - w:start]
    # 谱号正上方那一块是视频里的速度标记（♩=98），只该出现在开头一次；原样贴到
    # 每行行首会变成“每行都写着 ♩=98”。谱表第一根横线以上的杂物一律抹白，
    # 留 8px 余量给 G 谱号上端那个卷（它比最上面一根线还高一点）。
    rows = (block < 240).mean(axis=1)
    first = np.where(rows > 0.55)[0]
    if len(first):
        cut = max(0, int(first[0]) - 8)
        if cut > 0:
            block = block.copy()
            block[:cut, :] = 255
    return Image.fromarray(block).convert("RGB")


def cut_cells(canvas: np.ndarray, bars: List[int], m: float,
              y0: int, y1: int, header_w: int = 0
              ) -> Tuple[List[Tuple[int, int]], List[np.ndarray], int]:
    """按小节线切片。返回 (区间列表, 切片列表, 表头宽度)。

    长谱已经合并过，所以每个区间天然就是一个完整小节，不再需要“少于半个小节就丢”
    那套过滤 —— 那套会把真实存在的窄小节（只有全休止符的空小节，实测 94px）当
    残片扔掉。只丢 24px 以下的碎屑（系统起始双线留下的缝）。
    """
    if len(bars) < 3:
        return [], [], 0
    start = bars[0]
    if header_w <= 0:
        header_w = start if 40 <= start <= 260 else 0
    cells = []
    for a, b in zip(bars, bars[1:]):
        if b - a < 24:
            continue
        cells.append((a, b))
    return cells, [canvas[y0:y1, a:b] for a, b in cells], (start if header_w else 0)
