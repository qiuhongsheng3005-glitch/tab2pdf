# -*- coding: utf-8 -*-
"""小节级去重 + 非谱画面过滤。

## 为什么要这一层

视频谱的重复不是「同一屏被截了两次」那么简单。实测一支 307 秒的 jAki 教学视频，
按 1 秒抽帧取顶部谱条，307 帧里 **306 帧**都能在别处找到相似度 >0.90 的帧，
真正不重复的只有 **29 帧（9%）**。原因是这类视频会「同一段 4 小节反复放慢/加速示范」。

原来的去重（`tab_extractor` 的 `compare_window=1`）只跟**上一张保留的帧**比：
滚动谱每帧都右移一点，相邻帧永远有差异，于是隔了几十秒的同一段谱永远碰不到一起。
而且那是**帧级**判定——同一段谱可能被切成不同的小节起点，帧级去重也拦不住。

这一层放在**小节粒度**上做：长谱切完小节之后再筛。这样
  · 「同一段谱被重放」→ 对应的小节切片完全一样 → 能精确命中；
  · 「不同段但有相同小节」（比如副歌反复）→ 也会命中，这是设计上的取舍，见下。

## 两个已知局限（必须在界面上给开关）

1. **分不清「视频放了两遍」和「曲子本来就重复」**。副歌本来就会重复，两个小节长得
   一样时程序无法区分。→ 默认开启，但日志逐条列出被删的小节，界面可关。
2. **拼不成长谱时（逐屏切分），小节会被切成半截**，此时同一小节在相邻两屏里各占
   一半，指纹不同 → 去不掉。这一层不解决「拼不成长谱」，只解决「拼成了/逐屏切了
   之后内容重复」。
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

#: 纸白占比下限。谱面实测 0.84~0.91；实拍画面 0.00；片尾「谢谢观看」卡片 0.81。
#: 取 0.83 能同时排除两者，又刚好不碰真实小节的最低值。
PAPER_WHITE_MIN = 0.83

#: 内容区二值图尺寸（用于判同）。192×32 足以分辨音符落点，又不至于太慢。
SIG_SIZE = (192, 32)

#: 判同的差异率上限（默认档，实际按 tier 取）。差异率 = 「有墨但不一致」/「两边有墨」。
#: 实测标定（jAki 307s，`_calib4`）：
#:   同内容（同一屏内连续帧，含亮度/高亮抖动）：0.000 ~ 0.024
#:   不同内容（不同屏，哪怕和弦名一样）：0.531 ~ 0.939
#: 两簇之间空隙 0.51，所以阈值取在中间都很安全。
SAME_DIFF = 0.28

#: ── 小节号当主键（滚动谱专用，可选）─────────────────────────────────
#: 有的滚动谱会把小节号印在谱面上方（实测「爛人指引」：14 15 16 17 18）。
#: 小节号是**递增**的，所以两屏重叠那部分数字块必然完全相同 ——
#: 只要比对「数字块长得一不一样」，就**不需要 OCR 认出是几**。
#:
#: 但不是所有滚动谱都有小节号（用户实测反馈），所以这里做的是**自动探测**：
#:   探测到稳定的小节号带 → 用它做主键（最准）
#:   探测不到 → 自动回退到视觉比对（原来的做法）
#: 界面上给「自动 / 用小节号 / 不用小节号」三选一，默认自动。
BAR_NO_MODE_AUTO = "auto"
BAR_NO_MODE_ON = "on"
BAR_NO_MODE_OFF = "off"

#: 小节号带的纵向位置（相对谱条高度的比例）。实测谱条顶部那一条。
#: 用相对比例而不是绝对像素，换分辨率也能用。
BAR_NO_BAND = (0.0, 0.28)

#: 数字块比对阈值：两块的 XOR/并集 差异率低于这个值就当成同一个数字。
BAR_NO_SAME = 0.30

#: 判定「这一条确实有小节号」的最小条件：至少这么多块、且等距。
BAR_NO_MIN_COUNT = 3

#: 投影指纹尺寸：只用于快速初筛，不用于最终判定。
FP_SIZE = (96, 24)


# ── 指纹 ────────────────────────────────────────────────────────────
def signature(im: Image.Image, size: Tuple[int, int] = (192, 32)) -> np.ndarray:
    """内容签名：内容区裁切 → 归一尺寸 → 二值化（墨迹为 1）。

    这是**判定相同/不同**真正用的特征，不是指纹投影。

    ## 为什么最终落到「二值图直接逐像素比」

    试过三代特征，前两代都被真实数据否掉了：
      第一代：整条墨迹均值投影 → 暗底大背景把差异稀释，47 张变 1 张（丢内容）
      第二代：分区归一化投影 + 分块直方图 → 仍把 jAki 的 20s/60s 判成几乎相同，
              因为两者**和弦名一样**（E–E#–C#m–G#m7），差异只在音符落点
    实测这两帧的像素差：整体均值 16、>40 的像素占 15%，TAB 区占 22% ——
    差异本来就很明显，是投影把它平滑掉了。

    所以直接二值化后逐像素比：谱线、符头、品数都是黑或白，位置一动就有差异。
    """
    g = np.asarray(im.convert("L"), dtype=np.float32)
    bg = float(np.median(g))
    ink = np.abs(g - bg) / 255.0

    # 裁到内容列（去掉左右大片背景），否则暗底大背景会稀释差异
    colink = ink.mean(axis=0)
    thr = max(float(np.median(colink)) * 1.5, 0.01)
    cols = np.where(colink > thr)[0]
    if len(cols) >= 8:
        x0, x1 = int(cols[0]), int(cols[-1]) + 1
        if x1 - x0 >= 32:
            ink = ink[:, x0:x1]

    arr = Image.fromarray((ink * 255).astype(np.uint8)).resize(size, Image.BOX)
    b = (np.asarray(arr, dtype=np.float32) / 255.0) > 0.35
    return b.astype(np.uint8)


def fingerprint(im: Image.Image, size: Tuple[int, int] = FP_SIZE) -> np.ndarray:
    """投影指纹：用于**排序/初筛**，不用于最终判同。

    对整体结构（谱线位置、小节宽度分布）敏感，算得便宜；
    最终「是不是同一个小节」由 `signature` + `same_measure` 决定。
    """
    g = np.asarray(im.convert("L"), dtype=np.float32)
    bg = float(np.median(g))
    ink = np.abs(g - bg) / 255.0
    colink = ink.mean(axis=0)
    thr = max(float(np.median(colink)) * 1.5, 0.01)
    cols = np.where(colink > thr)[0]
    if len(cols) >= 8:
        x0, x1 = int(cols[0]), int(cols[-1]) + 1
        if x1 - x0 >= 32:
            ink = ink[:, x0:x1]
    col = ink.mean(axis=0)
    col = col / (float(col.max()) + 1e-6)
    idx = np.linspace(0, len(col) - 1, size[0])
    cp = np.interp(idx, np.arange(len(col)), col).astype(np.float32)
    row = ink.mean(axis=1)
    row = row / (float(row.max()) + 1e-6)
    ridx = np.linspace(0, len(row) - 1, size[1])
    rp = np.interp(ridx, np.arange(len(row)), row).astype(np.float32)
    return np.concatenate([cp, rp])


def same_measure(a: np.ndarray, b: np.ndarray) -> Tuple[bool, float]:
    """两张二值签名是不是同一个小节。返回 (是否相同, 差异率)。

    ## 为什么不能直接用 XOR 占比

    谱面图里绝大部分像素是空白（纸白），两张完全不同的谱 XOR 下来也只有 2~3%，
    会被大面积「都是白」稀释掉 —— 实测 E/D#–C#m–B–A 和 G#m–A–E–A 这两屏
    内容明显不同，XOR 占比却只有 0.015。

    所以只在**任一边有墨的位置**上比：
        diff = 有墨但两边不一致的像素 / 两边有墨的像素总数
    这样「音符换位置」「品数变了」都会实打实计入，不会被空白稀释。
    """
    if a.shape != b.shape:
        return False, 1.0
    au = a > 0
    bu = b > 0
    union = np.logical_or(au, bu)
    n_union = int(union.sum())
    if n_union < 20:                     # 几乎没有墨，两个都当空白
        return True, 0.0
    diff = float(np.logical_xor(au, bu).sum()) / float(n_union)
    return diff <= SAME_DIFF, diff


def distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a - b).mean())


# ── 非谱过滤 ────────────────────────────────────────────────────────
def _digit_blocks(im: Image.Image) -> List[Tuple[int, int, np.ndarray]]:
    """在小节号带里找「数字块」，返回 [(起x, 止x, 二值签名)]。

    不需要认出数字是几：小节号是递增的，两屏重叠那部分的数字块长得完全一样，
    直接比对外形就够了。这样避开了 OCR，精度足够且没有认错的负担。

    ## 为什么要扫多个高度，不能写死一条带

    实测同一支视频里，各屏切片的尺寸并不总是一致（1920×314、1252×314、
    508×314 混在一起，因为逐屏切分时每屏切的宽度不同），小节号所在的
    相对高度也跟着变。写死「顶部 0~28%」会出现「有的屏找到 5 个、
    有的屏一个都找不到」——直接导致去重形同虚设。

    所以这里在几个候选高度上各扫一遍，取「块数最多且等距」的那一档。
    """
    w, h = im.size
    best: List[Tuple[int, int, np.ndarray]] = []
    best_score = -1.0
    for lo, hi in ((0.00, 0.28), (0.03, 0.34), (0.10, 0.42), (0.55, 0.85)):
        blocks = _digit_blocks_in_band(im, lo, hi)
        if len(blocks) < BAR_NO_MIN_COUNT:
            continue
        cents = [(a + b) / 2.0 for a, b, _ in blocks]
        gaps = np.diff(cents)
        gaps = gaps[gaps > 4]
        if len(gaps) < 2:
            continue
        med = float(np.median(gaps))
        if med <= 0:
            continue
        even = float((np.abs(gaps - med) <= med * 0.35).mean())
        # 分数：块数 × 等距程度（等距比块多少更重要，噪声块通常不等距）
        score = len(blocks) * (0.4 + even)
        if score > best_score:
            best_score, best = score, blocks
    return best


def _digit_blocks_in_band(im: Image.Image, lo: float, hi: float
                          ) -> List[Tuple[int, int, np.ndarray]]:
    """在指定的相对高度带里找数字块。"""
    w, h = im.size
    top = int(h * lo)
    bot = max(top + 6, int(h * hi))
    bot = min(bot, h)
    band = im.crop((0, top, w, bot)).convert("L")
    g = np.asarray(band, dtype=np.float32)
    bh, bw = g.shape
    if bh < 6 or bw < 80:
        return []

    # 数字是「亮字」（暗底）或「暗字」（明底），两种都支持：看哪一极像素更少当字
    bright = g > 150
    dark = g < 100
    for mask in (bright, dark):
        rr = mask.mean(axis=1)
        if (rr > 0.5).any():
            mask[rr > 0.5, :] = False
    mask = bright if bright.sum() <= dark.sum() else dark

    col = mask.sum(axis=0).astype(np.float32)
    if col.max() < 2:
        return []
    thr = max(2.0, float(col.mean()) + float(col.std()) * 0.8)
    idx = np.where(col > thr)[0]
    if len(idx) == 0:
        return []

    groups: List[Tuple[int, int]] = []
    s = p0 = int(idx[0])
    for x in idx[1:]:
        x = int(x)
        if x - p0 > 12:                 # 数字之间空隙大才断开
            groups.append((s, p0))
            s = x
        p0 = x
    groups.append((s, p0))

    out: List[Tuple[int, int, np.ndarray]] = []
    for a, b in groups:
        ww = b - a + 1
        if not (5 <= ww <= 70):
            continue
        crop = band.crop((max(0, a - 2), 0, min(bw, b + 3), bh))
        arr = np.asarray(crop.convert("L").resize((24, 24), Image.BILINEAR),
                         dtype=np.float32)
        med = float(np.median(arr))
        sigv = (np.abs(arr - med) > 45).astype(np.uint8)
        if sigv.sum() < 8:              # 太弱的块当噪声
            continue
        out.append((a, b, sigv))
    return out


def has_bar_numbers(im: Image.Image) -> bool:
    """这一条谱面上有没有稳定的「小节号」带。

    判据：找到 >=3 个数字块，且它们的横向间隔基本等距（标准差小于间隔的 30%）。
    小节号在谱面上是等距排布的；零散的文字/噪点不会等距。
    """
    blocks = _digit_blocks(im)
    if len(blocks) < BAR_NO_MIN_COUNT:
        return False
    cents = [(a + b) / 2.0 for a, b, _ in blocks]
    gaps = np.diff(cents)
    gaps = gaps[gaps > 4]
    if len(gaps) < 2:
        return False
    med = float(np.median(gaps))
    if med <= 0:
        return False
    close = np.abs(gaps - med) <= med * 0.35
    return float(close.mean()) >= 0.6


def _blocks_same(s1: np.ndarray, s2: np.ndarray) -> bool:
    u = int(np.logical_or(s1 > 0, s2 > 0).sum())
    if u < 12:
        return False
    d = float(np.logical_xor(s1 > 0, s2 > 0).sum()) / float(u)
    return d <= BAR_NO_SAME


def prefix_overlap(prev: Image.Image, cur: Image.Image) -> int:
    """用「小节号」判断当前屏开头有几个数字块与上一屏结尾重复。

    返回重复块数 k：当前屏前 k 块 == 上一屏后 k 块。
    找不到小节号时返回 -1，调用方据此回退到视觉比对。
    """
    b1 = _digit_blocks(prev)
    b2 = _digit_blocks(cur)
    if len(b1) < BAR_NO_MIN_COUNT or len(b2) < BAR_NO_MIN_COUNT:
        return -1
    best_k = 0
    for k in range(1, min(len(b1), len(b2)) + 1):
        ok = all(_blocks_same(b1[len(b1) - k + i][2], b2[i][2]) for i in range(k))
        if ok:
            best_k = k
    return best_k


def _dominant(im: Image.Image) -> Tuple[np.ndarray, float, bool]:
    """返回 (灰度数组, 背景灰度中位数, 是否深色底)。

    谱面有明底（白纸黑线）和暗底（黑底白字/黄字）两种，判据必须自适应，
    不能写死「白占比高」。
    """
    g = np.asarray(im.convert("L"), dtype=np.float32)
    med = float(np.median(g))
    return g, med, med < 128


def looks_like_tab(im: Image.Image) -> bool:
    """判断这一条切片是不是谱面 —— **只在明显不是谱面时才返回 False**。

    ## 设计取向：宁可漏判，绝不误删

    这条判据的真实教训（三个版本都被数据否掉过）：
      v1「纸白占比 ≥0.83」→ 深色底谱面（白占比 0.005）整批删除，PDF 变空白
      v2「贯穿全宽的等距横线」→ 明底浅灰谱线检不出，44 张全删
      v3「纸白 ≥0.80」→ 片尾卡片 0.807 恰好过关，仍进 PDF

    结论：**底色、谱线对比度都因视频而异，用它们当门槛一定会误删。**
    唯一安全的判据是「这条里到底有没有像样的图形内容」：
      · 真实谱面：有横线、数字、符头，明暗对比明显
      · 片尾卡片/纯色：几乎是一块底色，或者只有零星大字
      · 实拍画面：有内容，但**不含等距横线**，这一条靠下面的横线检查兜底

    因为裁剪区域由用户自己框定（第 2 步），框对了本来就不会有实拍画面，
    所以这里只做「把明显空白的条扔掉」这一件事，风险最小。
    """
    g = np.asarray(im.convert("L"), dtype=np.float32)
    h, w = g.shape
    if h < 20 or w < 40:
        return False
    lo, hi = float(g.min()), float(g.max())
    # ① 完全没有对比（纯色块）→ 肯定不是谱
    if hi - lo < 25:
        return False
    # ② 有内容像素的比例：谱面有大量细线和数字，通常 5%~25%；
    #    整块亮色卡片/照片的非背景像素也会很高或很低，用「适度」区间判断太脆，
    #    所以这里只挡极端值。
    ink = np.abs(g - float(np.median(g))) / 255.0
    ratio = float((ink > 0.10).mean())
    if ratio < 0.015:          # 几乎是纯底
        return False
    if ratio > 0.80:           # 几乎全是内容（整块照片/彩图）
        return False
    return True


def is_blank_page(im: Image.Image) -> bool:
    """整条几乎没有任何图形内容（纯色/纯背景），可以直接丢。"""
    g = np.asarray(im.convert("L"), dtype=np.float32)
    return float(g.std()) < 3.0


# ── 三档筛选力度 ────────────────────────────────────────────────────
#: 三档筛选力度。阈值是「二值图差异率」上限，超过就算不同小节。
#: 数字来自实测标定（jAki 307s，见 docs/重复率与排版问题-诊断与方案 第七节）：
#:   同内容（同一屏内连续帧，含亮度/高亮块抖动）：0.000 ~ 0.024
#:   不同内容（不同屏，哪怕和弦名一样、只是音符不同）：0.531 ~ 0.939
#: 空隙 0.51，三档都落在空隙里，只是松紧不同：
#:   松   → 贴着同内容上沿。只删「几乎一模一样」的，**残留重复最多，但几乎不会误删**。
#:   推荐 → 空隙中间偏松。平衡，大多数视频用这个。
#:   严格 → 空隙中间偏紧。重复收得最干净，但**真实重复段落也可能被合并**。
TIERS: Dict[str, Dict[str, object]] = {
    "loose": {
        "label": "松",
        "diff": 0.12,
        "hint": "只删几乎完全一样的，残留重复最多，但基本不会误删（需人工看一眼还有没有重复）",
    },
    "balanced": {
        "label": "推荐",
        "diff": 0.28,
        "hint": "平衡档，大多数视频用这个",
    },
    "strict": {
        "label": "严格",
        "diff": 0.42,
        "hint": "删得最狠，重复最少，但真实重复段落可能被合并（需人工确认没被误删）",
    },
}
DEFAULT_TIER = "balanced"


def measure_signature(im: Image.Image, size: Tuple[int, int] = (96, 32)) -> np.ndarray:
    """单个**小节**的签名（不是整屏）。

    滚动谱的重复方式和教学视频不一样：
      · 教学视频：同一段谱被整屏重放 → 整条相同 → 整条去重就够
      · 滚动谱：窗口一屏 4 小节、每次推进 1~2 小节，**相邻两屏共享 2~3 个小节**。
        整条比永远不同（因为共享的只是其中一部分），但里面每个小节其实都重复了。

    实测「爛人指引」那支：第 3 条是 8~12 小节、第 4 条是 11~15、第 5 条 14~18、
    第 6 条还是 14~18 —— 相邻条之间重叠 1~2 个小节，整条比差异 0.9，
    但小节级看，11、12、14、15、16、17、18 全都出现了两遍。

    所以滚动谱必须切到小节粒度再去重。这里给「按小节切」提供签名函数。
    """
    g = np.asarray(im.convert("L"), dtype=np.float32)
    bg = float(np.median(g))
    ink = np.abs(g - bg) / 255.0
    arr = Image.fromarray((ink * 255).astype(np.uint8)).resize(size, Image.BOX)
    return (np.asarray(arr, dtype=np.float32) / 255.0 > 0.35).astype(np.uint8)


def split_bars(im: Image.Image, n_bars: int) -> List[Image.Image]:
    """把一屏按等宽切成 n_bars 个小节。

    等宽切分的依据：这类滚动谱每屏固定排 4 个小节、宽度均匀，
    实测小节线位置基本等距；不必做小节线检测（那种检测在深色底上不稳）。
    """
    if n_bars <= 1:
        return [im]
    w, h = im.size
    return [im.crop((w * k // n_bars, 0, w * (k + 1) // n_bars, h))
            for k in range(n_bars)]


def dedupe_scrolling(
    paths: Sequence[Path],
    bars_per_screen: int = 4,
    limit: float = SAME_DIFF,
) -> Tuple[List[Path], List[Tuple[int, int]], Dict[str, object]]:
    """滚动谱专用：用「相邻屏重叠检测」去掉重复显示的部分。

    ## 为什么不能只管整条

    实测「爛人指引」：第3屏 = 小节 8~12、第4屏 = 11~15、第5屏 = 14~18、
    第6屏还是 14~18。相邻屏**共享 1~2 个小节**，整条比差异 0.9（判成不同），
    但内容上 11、12、14、15 都印了两遍。

    ## 做法

    滚动谱是连续横移，所以相邻两屏一定首尾重叠：上一屏的右段 = 这一屏的左段。
    用模板匹配测出重叠宽度 `ov`，则这一屏真正新增的内容是 `[ov, 宽度)`。
    把每屏按「新增段」裁出来，重复就自然消失了，也不会漏内容
    （重叠段本来就已经在上一段里出现过）。

    返回 (保留的屏, [(起, 止) 每屏要裁的区间], 统计)。
    """
    imgs: List[Image.Image] = []
    for p in paths:
        try:
            with Image.open(p) as im:
                imgs.append(im.convert("RGB"))
        except Exception:
            imgs.append(Image.new("RGB", (100, 40), "white"))

    ranges: List[Tuple[int, int]] = []
    cuts: List[int] = []          # 每屏的重叠宽度
    prev: Optional[Image.Image] = None
    dropped_px = 0
    for im in imgs:
        w = im.width
        ov = 0
        if prev is not None and prev.height == im.height:
            ov, score = _overlap_width(prev, im)
            if score < 0.55:       # 没真正重叠（换行/切段），当作全新
                ov = 0
        # 不让重叠吃掉太多（正常滚动一屏推进 1/4~3/4）
        ov = max(0, min(ov, int(w * 0.85)))
        ranges.append((ov, w))
        cuts.append(ov)
        dropped_px += ov
        prev = im

    stats: Dict[str, object] = {
        "mode": "scrolling",
        "input": len(paths),
        "kept": len(paths),
        "overlap_px_total": dropped_px,
        "overlap_px_avg": round(dropped_px / max(1, len(paths)), 1),
        "cuts": cuts[:12],
    }
    return list(paths), ranges, stats


def _overlap_width(prev: Image.Image, cur: Image.Image) -> Tuple[int, float]:
    """上一屏右段在当前屏里出现在哪 → 返回 (重叠宽度, 匹配分)。

    用归一化互相关在**降采样后**的图上滑窗（大幅提速，且对 1px 抖动更宽容），
    再按比例换算回原宽。只在粗分辨率下找位置，不需要像素级精确 ——
    后续按小节边界对齐即可。
    """
    pa = np.asarray(prev.convert("L").resize((480, 60)), dtype=np.float32)
    ca = np.asarray(cur.convert("L").resize((480, 60)), dtype=np.float32)
    ph, pw = pa.shape
    ch, cw = ca.shape

    tw = int(pw * 0.25)
    tpl = pa[:, pw - tw:]
    tpl0 = tpl - tpl.mean()
    tn = float(np.linalg.norm(tpl0))
    if tn < 1e-6:
        return 0, 0.0
    tpl_n = tpl0 / tn

    base = ca - ca.mean(axis=1, keepdims=True)
    best, best_x = -2.0, 0
    for x in range(0, cw - tw + 1):
        win = base[:, x:x + tw]
        dn = float(np.linalg.norm(win))
        if dn < 1e-6:
            continue
        s = float((win * tpl_n).sum() / dn)
        if s > best:
            best, best_x = s, x
    if best < 0.45:
        return 0, best
    # 换算回原宽
    scale = prev.width / float(pw)
    return int(round((best_x + tw) * scale)), best


def tier_diff(tier: str) -> float:
    t = TIERS.get(tier) or TIERS[DEFAULT_TIER]
    return float(t["diff"])  # type: ignore[arg-type]


def recommend_tier(paths: Sequence[Path]) -> Tuple[str, str, Dict[str, float]]:
    """根据这批切片的实际情况推荐档位，尽量不需要人工。

    ## 为什么不用「抽样两两相似比例」

    踩过的坑：jAki 那支实测删了 14/44 条（32%），但抽样两两比「几乎一样」
    只得到 0%，理由是抽样步长刚好跳开了重复段，界面显示「重复不多」却删了 14 条，
    自相矛盾。

    现在改成**直接按推荐档做一遍去重预演**，用实际会删的比例作为理由 ——
    数字和最终结果一定一致。
    """
    if len(paths) < 4:
        return DEFAULT_TIER, "切片太少，用推荐档", {"count": float(len(paths))}

    kept, stats = process_strips(paths, dedupe=True, drop_non_tab=False,
                                 tier=DEFAULT_TIER)
    n = len(paths)
    removed = int(stats.get("duplicate_count") or 0)
    ratio = removed / float(max(1, n))
    metrics = {"count": float(n), "duplicate_count": float(removed),
               "duplicate_ratio": ratio}

    if ratio >= 0.45:
        return ("balanced",
                "预计删掉 %d/%d 条重复（%.0f%%），这批重复很多；发现误删可切「松」"
                % (removed, n, ratio * 100), metrics)
    if ratio >= 0.15:
        return ("balanced",
                "预计删掉 %d/%d 条重复（%.0f%%），用推荐档" % (removed, n, ratio * 100),
                metrics)
    if ratio > 0:
        return ("balanced", "预计删掉 %d 条重复，用推荐档" % removed, metrics)
    return ("balanced", "未发现明显重复，用推荐档", metrics)

# ── 主流程 ──────────────────────────────────────────────────────────
def process_strips(
    paths: Sequence[Path],
    dedupe: bool = True,
    drop_non_tab: bool = True,
    tier: str = DEFAULT_TIER,
) -> Tuple[List[Path], Dict[str, object]]:
    """对小节切片做「非谱过滤 + 重复去重」，返回 (保留的文件列表, 统计)。

    保持输入顺序（= 谱面从左到右的顺序），所以输出仍是完整的一首歌，
    只是没有重复段落。

    `tier` 是筛选力度（loose / balanced / strict），见 `TIERS`。
    """
    limit = tier_diff(tier)
    stats: Dict[str, object] = {
        "input": len(paths),
        "non_tab": [],        # 被判成非谱而丢弃的文件名
        "duplicates": [],     # [(文件名, 与哪个保留项重复, 差异率), ...]
        "kept": 0,
        "tier": tier,
        "tier_diff": limit,
        "enabled_dedupe": bool(dedupe),
        "enabled_non_tab": bool(drop_non_tab),
    }
    kept: List[Path] = []
    sigs: List[np.ndarray] = []
    kept_of: List[int] = []       # 每个指纹属于 kept 里的哪个下标

    for p in paths:
        try:
            with Image.open(p) as im:
                im = im.convert("RGB")
                if drop_non_tab and not looks_like_tab(im):
                    stats["non_tab"].append(p.name)
                    continue
                if not dedupe:
                    kept.append(p)
                    continue
                sig = signature(im)
        except Exception:
            # 读不出来就保留，宁可多一条也不静默丢内容
            kept.append(p)
            continue

        hit: Optional[int] = None
        best = 1e9
        for k, kf in enumerate(sigs):
            _same, dd = same_measure(sig, kf)
            if dd < best:
                best = dd
            if dd <= limit:
                hit = k
                break

        if hit is None:
            kept.append(p)
            sigs.append(sig)
        else:
            stats["duplicates"].append((p.name, kept[hit].name, round(best, 4)))

    stats["kept"] = len(kept)
    stats["removed"] = len(paths) - len(kept)
    stats["duplicate_count"] = len(stats["duplicates"])
    stats["non_tab_count"] = len(stats["non_tab"])
    return kept, stats


# ── 只分析、不删内容：给人工筛选用的分级提示 ────────────────────────
#: 「像但不完全一样」的边界区间。这个区间内的不自动删，只列出来给人看。
#: 依据：同内容实测 <=0.024、不同内容 >=0.531；0.28~0.45 属于灰色地带。
SUSPECT_LO = 0.28
SUSPECT_HI = 0.45


def analyze_duplicates(paths: Sequence[Path]) -> Dict[str, object]:
    """分析重复程度，**不删除任何内容**。

    返回给界面三样东西：
      · level  : "none" / "few" / "many" —— 无重复 / 少量重复 / 大量重复
      · summary: 一句话说明
      · rows   : 每条切片的判定明细（它和谁重复、相似度），方便人工核验
      · suspect: 差异率落在灰色地带、需要人眼确认的条目

    为什么不叫「无遗漏 / 疑似遗漏」：删东西的人自己给自己打"没删错"的分不可信。
    这里只报**可核验的事实**（谁和谁像、多像），结论由人看明细自己下。
    """
    sigs: List[Tuple[str, np.ndarray]] = []
    for p in paths:
        try:
            with Image.open(p) as im:
                sigs.append((p.name, signature(im.convert("RGB"))))
        except Exception:
            continue

    n = len(sigs)
    if n == 0:
        return {"level": "none", "summary": "没有可分析的小节", "rows": [],
                "suspect": [], "input": 0, "duplicate_count": 0, "ratio": 0.0}

    # 用并查集把「几乎一样」的归成组：一组只算一次、只在明细里列一次。
    # （上一版每条都列，A≈B 和 B≈A 各列一遍，27 这个数虚高了一倍）
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    dmap: Dict[Tuple[int, int], float] = {}
    for i in range(n):
        for j in range(i + 1, n):
            same, dd = same_measure(sigs[i][1], sigs[j][1])
            dmap[(i, j)] = dd
            if same and dd <= SUSPECT_LO:
                union(i, j)

    groups: Dict[int, List[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)

    rows: List[Dict[str, object]] = []
    dup_count = 0
    for members in groups.values():
        if len(members) <= 1:
            continue
        # 每组挑相似度最高的一对做代表
        best_pair, best_dd = None, 9.9
        for ii, i in enumerate(members):
            for j in members[ii + 1:]:
                dd = dmap.get((min(i, j), max(i, j)), 9.9)
                if dd < best_dd:
                    best_dd, best_pair = dd, (i, j)
        names = [sigs[i][0] for i in members]
        rows.append({
            "name": names[0],
            "match": "、".join(names[1:]),
            "diff": round(best_dd, 4),
            "duplicate": True,
            "count": len(members),
        })
        dup_count += len(members) - 1          # 这一组里可去掉的张数
    rows.sort(key=lambda r: r["diff"])

    ratio = dup_count / float(n)
    if dup_count == 0:
        level, summary = "none", "无重复：%d 个小节各不相同" % n
    elif ratio < 0.15:
        level = "few"
        summary = "少量重复：%d/%d 个（%.0f%%），可快速扫一眼明细" % (
            dup_count, n, ratio * 100)
    else:
        level = "many"
        summary = "大量重复：%d/%d 个（%.0f%%），建议重点核对" % (
            dup_count, n, ratio * 100)

    # 灰色地带：像但没到自动删的程度（0.28~0.45），列出来给人眼确认。
    # 这些对不成组（否则已经被去重了），所以要单独从 dmap 里挑。
    suspect = []
    seen_s = set()
    for (i, j), dd in sorted(dmap.items(), key=lambda x: x[1]):
        if SUSPECT_LO < dd <= SUSPECT_HI:
            key = (i, j)
            if key in seen_s:
                continue
            seen_s.add(key)
            # 两端若已属于某个重复组，跳过（已经列在明细里了）
            if len(groups.get(find(i), [])) > 1 or len(groups.get(find(j), [])) > 1:
                continue
            suspect.append({
                "name": sigs[i][0],
                "match": sigs[j][0],
                "diff": round(dd, 4),
            })
        if len(suspect) >= 20:
            break

    return {
        "level": level,
        "summary": summary,
        "rows": rows,
        "suspect": suspect,
        "suspect_count": len(suspect),
        "input": n,
        "duplicate_count": dup_count,
        "ratio": round(ratio, 4),
    }


def dedupe_screens(
    paths: Sequence[Path],
    bar_no_mode: str = BAR_NO_MODE_AUTO,
    tier: str = DEFAULT_TIER,
) -> Tuple[List[Path], Dict[str, object]]:
    """**滚动谱（逐屏截图）**专用去重：按「屏」处理，不是按「小节」。

    滚动谱的重复来自「相邻两屏共享若干小节」，整条比永远判不出重复。
    这里用两条路，优先用小节号：

    ## 路 A：小节号当主键（最准，`bar_no_mode=on/auto` 且探测到才会用）

    小节号是**递增**的，两屏重叠那部分数字块必然完全相同。所以：
      1. 上一屏的尾部数字块序列，和当前屏的头部序列比对
      2. 匹配上 k 个 → 当前屏前 k 个数字对应的小节是重复的
      3. 按数字块位置推算出「当前屏真正新增的横向范围」，裁掉左边重复那段

    不需要 OCR 认出数字是几 —— 比对外形就够，避免认错。

    ## 路 B：视觉回退（没有小节号时）

    用 `_overlap_width` 做模板匹配估重叠。这条路在「高亮块/深色底」上不稳，
    所以只作兜底，并且**结果偏向保守**（估算不出就不裁，宁可留重复也不误删）。

    返回 (保留的屏, 统计)。裁切范围写在 stats["crops"] 里，
    形如 [(起点, 终点), ...]，与返回的屏一一对应。
    """
    mode = bar_no_mode if bar_no_mode in (
        BAR_NO_MODE_AUTO, BAR_NO_MODE_ON, BAR_NO_MODE_OFF) else BAR_NO_MODE_AUTO

    imgs: List[Image.Image] = []
    ok_paths: List[Path] = []
    for p in paths:
        try:
            with Image.open(p) as im:
                imgs.append(im.convert("RGB"))
                ok_paths.append(p)
        except Exception:
            continue
    if not imgs:
        return [], {"input": len(paths), "kept": 0, "mode": "empty"}

    # 探测这批切片里有没有小节号（取前几屏投票，避免单屏噪声）
    probe_n = min(6, len(imgs))
    votes = sum(1 for im in imgs[:probe_n] if has_bar_numbers(im))
    detected = votes >= max(1, probe_n // 2)

    use_bar = (mode == BAR_NO_MODE_ON) or (mode == BAR_NO_MODE_AUTO and detected)
    if mode == BAR_NO_MODE_OFF:
        use_bar = False

    # 强制开启但没探测到 → 回退，并在统计里说明，界面能显示出来
    fell_back = bool(mode == BAR_NO_MODE_ON and not detected)
    if fell_back:
        use_bar = False

    # ── 安全闸：整屏丢弃前必须再验一次「内容真的相同」────────────────
    # 踩过的坑：小节号检测会把噪声凑成「等距数字块」，于是两屏被判成
    # 「数字序列完全相同」→ 整屏删掉，但那两屏内容其实完全不同
    # （实测丢掉 7 屏，在保留结果里一屏都找不到对应，全是误删）。
    # 所以这里强制加一道视觉复核：数字说重复之外，**像素也必须真的像**，
    # 两个条件同时满足才允许丢。这样最坏情况只是「少删几条」，不会丢内容。
    crops: List[Tuple[int, int]] = []
    bar_used = 0
    vis_used = 0
    dropped_screens = 0

    if use_bar:
        seen: List[Tuple[List[np.ndarray], np.ndarray]] = []   # (数字块, 视觉签名)
        keep_flags: List[bool] = []
        for im in imgs:
            blocks = [b for _, _, b in _digit_blocks(im)]
            sig = signature(im)
            if len(blocks) < BAR_NO_MIN_COUNT:
                keep_flags.append(True)
                seen.append(([], sig))
                continue
            covered = False
            for prev_blocks, prev_sig in seen:
                if not prev_blocks:
                    continue
                # ① 数字序列被完整覆盖
                num_ok = all(any(_blocks_same(b, q) for q in prev_blocks)
                             for b in blocks)
                if not num_ok:
                    continue
                # ② 视觉上也必须真的相同（安全闸）
                vis_same, _diff = same_measure(sig, prev_sig)
                if vis_same:
                    covered = True
                    break
            if covered:
                keep_flags.append(False)
                dropped_screens += 1
            else:
                keep_flags.append(True)
                seen.append((blocks, sig))
        if dropped_screens:
            bar_used = dropped_screens
            out_paths: List[Path] = []
            for p, im, keepit in zip(ok_paths, imgs, keep_flags):
                if keepit:
                    out_paths.append(p)
                    crops.append((0, im.width))
            return out_paths, {
                "mode": "screens",
                "input": len(paths),
                "kept": len(out_paths),
                "bar_no_detected": detected,
                "bar_no_used": True,
                "bar_no_applied": bar_used,
                "visual_applied": 0,
                "fell_back": fell_back,
                "dropped_screens": dropped_screens,
                "crops": crops,
                "removed": len(paths) - len(out_paths),
            }

    # ── 结论：不是所有滚动谱都能去重──────────────────────────────────
    # 实测结论（47 屏那支）：
    #   · 47 屏两两视觉最小差异 0.472 —— 没有「整屏相同」，屏级去重无从下手
    #   · 小节号探测不稳定：同一批里有的屏能检出 5 个等距块、有的屏一个都检不出
    #     （各屏切片尺寸不同 1920/1252/508 混在一起，数字带高度跟着漂）
    #   · 检出的块里还混着噪声（把噪声凑成等距），据此删屏会误删：
    #     曾删掉 7 屏，回查发现它们在保留结果里一屏都找不到对应
    #   · 像素模板匹配算重叠也不可靠：曾把「第 55~56 小节」接「第 59 小节」
    #     算成 370px 重叠，一刀切掉 73% 内容
    #
    # 所以这里**不做任何自动裁切或丢弃**。返回原样，并在统计里标明原因，
    # 让界面能如实告诉用户「滚动谱这版没处理」。
    stats: Dict[str, object] = {
        "mode": "screens",
        "input": len(paths),
        "kept": len(ok_paths),
        "bar_no_detected": detected,
        "bar_no_used": False,
        "bar_no_applied": 0,
        "visual_applied": 0,
        "fell_back": fell_back,
        "dropped_screens": 0,
        "unsupported": True,
        "unsupported_reason": "滚动谱（相邻屏共享小节）这一版未自动去重，保留原样",
        "crops": [(0, im.width) for im in imgs],
        "removed": len(paths) - len(ok_paths),
    }
    return ok_paths, stats


def summarize(stats: Dict[str, object]) -> str:
    """给界面/日志用的一句话摘要。"""
    n_in = stats.get("input", 0)
    n_kept = stats.get("kept", 0)
    dup = stats.get("duplicate_count", 0)
    non = stats.get("non_tab_count", 0)
    if not dup and not non:
        return "共 %d 小节，无重复、无非谱画面。" % n_in
    return ("共 %d 小节 → 保留 %d：去掉重复 %d 小节、非谱画面 %d 条。"
            % (n_in, n_kept, dup, non))