# -*- coding: utf-8 -*-
"""滚动谱引擎（v3.12）：把 y1ng-h0ng/tabextract 的滚动拼接接到谱转PDF。

## 定位

翻页谱走原有引擎（tab_extractor）；用户在第 2 步明确选择「滚动谱」时，
后台线程跑 tabextract 的定位→扫描→多帧合成→翻页补帧拼接，得到
**按小节重排好的谱行图像**（`result.rows`），再用 pymupdf 排版成
A4 PDF —— 与翻页谱产物同界面、同下载按钮。

## 为什么不用它的 PDF 输出

tabextract.pdfout 依赖 reportlab；宿主已有 pymupdf（pdf_render.py 在用）。
多带一个 2MB 的 PDF 库只为排版 22 张行图不划算，且字体/页边距/页码样式
会和翻页谱 PDF 不一致。所以这里只借它的**拼接**，排版走宿主。

## 为什么手动选谱型而不是自动

实测（2026-12-31）：tabextract 在低清翻页谱上会自动定位失败、只提取 6 页、
5 个接缝全部 unresolved；而宿主的翻页引擎在同一支视频上 44→30 无重复无遗漏。
自动判定一旦判错，用户拿到的是残缺结果还不知道。所以谱型由用户在第 2 步
明确选择，默认翻页（行为与 v3.11 完全一致）。

## 线程模型

- 跑在 daemon 线程；`cancel_event` 接宿主的取消
- 进度回调写 SCROLL_STATE（pipeline 的 progress(pct,msg) 与 tabextract 的
  log 双路都接进来），前端轮询 `/api/scroll_status`
- 产物：runs/<job>/scroll/score.pdf + scroll_report.json
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from runtime_paths import data_dir

#: 线程安全的状态：job_id → 进度/状态/错误/产物
SCROLL_STATE: Dict[str, Dict[str, Any]] = {}
SCROLL_LOCK = threading.Lock()

#: 采样帧率。6fps 是 tabextract 默认；实测 224s 视频约 5 分钟跑完。
SAMPLE_FPS = 6.0

#: PDF 内嵌图 DPI（tabextract 默认 300 太重；150 实测够清晰且省一半时间）
DPI = 150


def _import_tabextract():
    """惰性导入滚动引擎。vendor 进包后 import tabextract 即可用。"""
    import tabextract  # noqa: F401
    from tabextract.pipeline import inspect_video, recover_page
    from tabextract.pages import scan_segments, load_segment_frames
    from tabextract.clean import clean_frames, infer_polarity, CLEAN_VERSION
    from tabextract.geometry import staff_groups, trim_vertical
    from tabextract.stitch import assemble_score, _measure_units, Assembly
    from tabextract.rowlayout import compact_row, justify_row
    from tabextract.scroll import make_scroll_bridge
    return {
        'inspect_video': inspect_video,
        'scan_segments': scan_segments,
        'load_segment_frames': load_segment_frames,
        'clean_frames': clean_frames,
        'infer_polarity': infer_polarity,
        'CLEAN_VERSION': CLEAN_VERSION,
        'staff_groups': staff_groups,
        'trim_vertical': trim_vertical,
        'assemble_score': assemble_score,
        '_measure_units': _measure_units,
        'Assembly': Assembly,
        'compact_row': compact_row,
        'justify_row': justify_row,
        'make_scroll_bridge': make_scroll_bridge,
        'recover_page': recover_page,
    }


# ── 均匀排版（v3.12.2）─────────────────────────────────────────────
# 引擎原生的 assemble_score 按「每行宽度接近内容宽」做动态规划：小节有宽有窄
# （实测 137~2553px，差 18 倍），于是每行小节数在 1~8 之间乱跳（4×9 行、5×9 行、
# 3×8 行、2×6 行、8×2 行、6×1 行、1×1 行）——用户看到的「有的 5 个有的 6 个有的
# 7 个、排版不均匀」。这里改成：把所有小节单元串成一条流，按固定 N 个小节切行，
# 只有最后一行允许余数（不硬凑、不拉伸）。N 自动选：取使行数最少、且行宽中位
# 最接近内容宽的 N。
#
# 行高也要齐：各行从长谱里裁出来时谱线位置不同（实测 top_gap 14~242px），
# 直接堆叠会出现「有的行贴着上一行、有的行上面一大片空」。所以每行按谱线裁到
# 固定上下边距，再交给 PDF 排版。

#: 每行小节数的候选（与 tabextract 一致：1~8）
ROW_UNIT_CHOICES = (3, 4, 5, 6, 7, 8)


def _choose_unit_count(units_by_run, staff_spacing):
    """自动选每行小节数 N：行不跨 run，按各 run 分别均分后统计。

    目标：行数少（字大）+ 残行少 + 行宽贴近内容宽。返回 N。
    """
    target_w = staff_spacing * 74.0
    total = sum(len(u) for u in units_by_run)
    if total == 0:
        return 4
    best = None
    for N in ROW_UNIT_CHOICES:
        if N > total:
            continue
        rows = 0
        tail = 0
        widths = []
        for units in units_by_run:
            n = len(units)
            if n == 0:
                continue
            full = n // N
            rem = n % N
            rows += full + (1 if rem else 0)
            if rem:
                tail += 1
            for i in range(0, n - rem, N):
                widths.append(sum(u[3] - u[2] for u in units[i:i + N]))
            if rem:
                widths.append(sum(u[3] - u[2] for u in units[n - rem:n]))
        if rows == 0 or not widths:
            continue
        med = float(np.median(widths))
        ratio = med / max(1.0, target_w)
        # 以「行宽贴近理想行宽」为主：太窄会被放大成糊字/留白，太宽字就小
        penalty = abs(float(np.log(max(1e-6, ratio)))) * 4.0
        if ratio < 0.55:
            penalty += 3.0 + (0.55 - ratio) * 10
        # 残行只作轻罚（各 N 残行数都差不多，不该主导选择）
        penalty += tail * 0.15
        cand = (penalty, N, rows, tail, med)
        if best is None or cand[0] < best[0]:
            best = cand
    return best[1] if best else 4


def _build_uniform_rows(runs, staff_spacing, N, eng):
    """把 runs 的小节单元串成一条流，按固定 N 切行，返回 (rows, infos)。

    行构建复刻 tabextract.stitch.assemble_score 的切片 + 小节号搬运 +
    trim_vertical（含琴头标注/技巧符号的原始像素都保留）。
    """
    trim_vertical = eng['trim_vertical']
    MeasureUnits = eng['_measure_units']
    Assembly = eng['Assembly']
    import cv2

    run_lines = []
    stream = []          # [(run_idx, unit)]
    for ri, run in enumerate(runs):
        dummy = Assembly()
        units = MeasureUnits(run, dummy, ri)
        run_lines.append(eng['staff_groups'](run))
        for u in units:
            stream.append((ri, u))
    if not stream:
        return [], []

    rows, infos = [], []
    measures = 0
    complete_total = 0
    # v3.12.2：每个 run 内按 N 个完整小节切行；run 末尾的「不完整残片」
    # （unresolved 接缝截断后剩下的半小节/终止线）并到该 run 的最后一行尾部，
    # 不单独占一行——单独占行会出现几乎空白的谱线行（实测 row32/35 只有 480px
    # 宽的竖线残片）。内容一个字不丢，只是不再孤独成行。
    for ri, run in enumerate(runs):
        run_units = [u for rj, u in stream if rj == ri]
        if not run_units:
            continue
        lines = run_lines[ri]
        space = staff_spacing
        side = round(space * 2)

        def _make_row(group):
            left, right = group[0][2], group[-1][3]
            row = np.pad(run[:, left:right], ((0, 0), (side, side)), constant_values=255)
            if lines:
                top = lines[0][0]
                label_top = max(0, round(top - space * 1.15))
                label_bottom = max(label_top + 1, round(top - space * 0.16))
                for boundary, is_left in [(group[0][4], True), (group[-1][5], False)]:
                    if boundary is None:
                        continue
                    a = max(0, boundary - side)
                    b = min(run.shape[1], boundary + round(space * 1.8))
                    if a >= b:
                        continue
                    patch = run[:label_bottom, a:b]
                    cnt, labels, stats, _ = cv2.connectedComponentsWithStats(
                        (patch < 245).astype(np.uint8), 8)
                    for k in range(1, cnt):
                        x, y, w, h, area = stats[k]
                        if w > space * 2 or h > space * 2:
                            continue
                        center = a + x + w / 2
                        is_number = (y >= label_top - space * 0.15 and h >= space * 0.2
                                     and boundary - space * 1.8 <= center <= boundary + space * 1.4)
                        belongs_right = is_number or center >= boundary
                        keep = belongs_right if is_left else not belongs_right
                        yy, xx = np.where(labels == k)
                        gx = a + xx - left + side
                        valid = (gx >= 0) & (gx < row.shape[1])
                        if keep:
                            row[yy[valid], gx[valid]] = patch[yy[valid], xx[valid]]
                        else:
                            row[yy[valid], gx[valid]] = 255
            return trim_vertical(row, margin=12)

        # 把单元分成「完整小节」+「末尾残片」
        complete_units = [u for u in run_units if u[1]]
        # 残片 = 最后那个 incomplete（若有）
        tail_units = []
        while run_units and not run_units[-1][1]:
            tail_units.insert(0, run_units.pop())
        n = len(run_units)
        groups = [run_units[i:i + N] for i in range(0, n, N)]
        if tail_units:
            if groups:
                groups[-1] = groups[-1] + tail_units   # 并到该 run 最后一行尾部
            else:
                groups = [tail_units]
        # 太窄的残余行（不足 N 的尾行）并入上一行：否则它只有 1~2 个小节，
        # 放大到 1.2 倍仍远不够满宽 → 在 PDF 里就是一条几乎空白的窄行。
        merged_groups = []
        for g in groups:
            if (merged_groups and len(g) < N
                    and len(merged_groups[-1]) + len(g) <= N + 2):
                merged_groups[-1] = merged_groups[-1] + g
            elif (merged_groups and len(g) <= 2
                  and sum(u[3] - u[2] for u in g) < staff_spacing * 30):
                # 宽度极窄（1~2 个空小节）→ 并入上一行
                merged_groups[-1] = merged_groups[-1] + g
            else:
                merged_groups.append(list(g))
        groups = merged_groups
        for gi, group in enumerate(groups):
            row = _make_row(group)
            count = len(group)
            complete = sum(int(u[1]) for u in group)
            rows.append(row)
            infos.append({'run': ri + 1, 'first_unit': measures + 1, 'units': count,
                          'complete': complete, 'width': row.shape[1],
                          'height': row.shape[0], 'target_units': N,
                          'end_of_run': gi == len(groups) - 1})
            measures += count
            complete_total += complete
    return rows, infos


def _normalize_row_widths(rows, infos, staff_spacing, eng):
    """行内用 compact/justify 对到同一目标宽（只增删空白，不缩放字形）；
    实在对不齐（标注挡住空白）才整体缩放，并把缩放限制在合理范围。"""
    compact_row = eng['compact_row']
    justify_row = eng['justify_row']
    widths = [r.shape[1] for r in rows]
    longest = max(widths)
    content_width = staff_spacing * 74.0
    # 与引擎一致：目标宽不低于内容宽*0.85，也不高于最长行
    target = min(longest, max(round(content_width) + 2 * round(staff_spacing * 2),
                              int(np.ceil(longest * 0.85))))
    import cv2
    scales = []
    for idx, (row, info) in enumerate(zip(rows, infos)):
        info['natural_width'] = row.shape[1]
        info['target_width'] = target
        info['horizontal_scale'] = 1.0
        groups = eng['staff_groups'](row)
        if groups:
            comp, rem = compact_row(row, groups[0], target)
            exp, ins = justify_row(comp, groups[0], target)
            rows[idx] = exp
            info['width'] = exp.shape[1]
        if rows[idx].shape[1] != target:
            src = rows[idx]
            sc = target / float(src.shape[1])
            # 只允许 0.85~1.2 的缩放；超出就夹住，宁可这一行短一点/长一点
            sc = max(0.85, min(1.2, sc))
            neww = int(round(src.shape[1] * sc))
            rows[idx] = cv2.resize(src, (neww, src.shape[0]),
                                   interpolation=cv2.INTER_LANCZOS4)
            info['horizontal_scale'] = sc
            info['width'] = neww
        scales.append(info['horizontal_scale'])
    return target, scales


def _staff_align_rows(rows, eng):
    """把每行的谱线顶对齐到同一高度（v3.12.2）。

    各行从长谱里裁出来时谱线位置不同（实测 top 14~242px、行高 256~483px），
    直接堆叠会出现「有的行贴着上一行、有的行上面一大片空白」。这里把谱线
    统一垫到同一 y（取最大 top），行高统一到最大需要的高度。多出来的是
    白色留白，不切任何内容。
    """
    staff_tops = []
    for r in rows:
        g = eng['staff_groups'](r)
        staff_tops.append(float(g[0][0]) if g else None)

    valid = [t for t in staff_tops if t is not None]
    if len(valid) < len(rows) or not valid:
        # 有行没有谱线（极少）：保持原样，不冒险对齐
        return rows, [0.0] * len(rows)

    palette = max(valid)
    bottom = max(float(r.shape[0]) - t for r, t in zip(rows, staff_tops))
    total_h = int(np.ceil(palette + bottom))
    out = []
    for r, t in zip(rows, staff_tops):
        pad = int(round(palette - t))
        canvas = np.full((total_h, r.shape[1]), 255, dtype=r.dtype)
        end = min(total_h, pad + r.shape[0])
        canvas[pad:end, :] = r[:max(0, end - pad), :]
        out.append(canvas)
    return out, [float(palette)] * len(rows)


def scroll_state(job_id: str) -> Optional[Dict[str, Any]]:
    with SCROLL_LOCK:
        st = SCROLL_STATE.get(job_id)
        return dict(st) if st else None


def _set_state(job_id: str, **kw) -> None:
    with SCROLL_LOCK:
        st = SCROLL_STATE.setdefault(job_id, {})
        st.update(kw)


def layout_rows_pymupdf(rows: List[np.ndarray], doc, staff_spacing: float = 21.0,
                        title: str = '', notes: Optional[List[str]] = None,
                        row_tops: Optional[List[float]] = None) -> int:
    """把谱行图像排成 A4 页（pymupdf 版，替代 reportlab）。

    v3.12.2：按谱线基线对齐。各行是从长谱里裁出来的，谱线在图里的垂直
    位置不一样（实测 14~242px），直接堆叠会出现「有的行上面一大片空白、
    有的行贴着上一行」。给了 row_tops（每行谱线顶部距行图上沿的像素）时，
    排版按「谱线顶对齐」来算 y，视觉上行距一致。
    """
    A4_W, A4_H = 595.28, 841.89
    margin = 42.52
    content_w = A4_W - 2 * margin
    max_w = max(int(r.shape[1]) for r in rows)
    scale = min(6.5 / max(1e-6, staff_spacing), content_w / max_w)
    # v3.12.2：调用方已用 _staff_align_rows 把每行谱线顶对齐到同一位置、
    # 行高统一。这里只需按统一行高堆叠（row_tops 参数保留兼容旧调用）。
    heights = [r.shape[0] * scale for r in rows]
    if any(h > A4_H - 155 for h in heights):
        raise ValueError('谱表过高，无法在一页内清晰放置；请重新框选谱面')

    # 分页：第一页标题占 44pt
    first_cap = A4_H - 2 * margin - 44
    other_cap = A4_H - 2 * margin
    layouts: List[List[int]] = []
    cur: List[int] = []
    used = 0.0
    for idx, h in enumerate(heights):
        cap = first_cap if not layouts else other_cap
        add = h + 14
        if cur and used + add > cap:
            layouts.append(cur)
            cur, used = [], 0.0
        cur.append(idx)
        used += add
    if cur:
        layouts.append(cur)

    import pymupdf
    import tempfile
    from PIL import Image as PILImage
    tmpdir = Path(tempfile.mkdtemp(prefix='tab2pdf-scroll-'))
    paths: List[str] = []
    for i, r in enumerate(rows):
        p = tmpdir / f'row_{i:02}.png'
        PILImage.fromarray(r).save(p)
        paths.append(str(p))

    for pi, layout in enumerate(layouts):
        page = doc.new_page(width=A4_W, height=A4_H)
        y = margin
        if pi == 0 and title:
            page.insert_text((margin, y + 14), title, fontsize=15,
                             fontname='china-s', color=(0.12, 0.15, 0.18))
            page.insert_text((margin, y + 30), '吉他六线谱', fontsize=9,
                             fontname='china-s', color=(0.45, 0.47, 0.5))
            y += 44
        for idx in layout:
            r = rows[idx]
            w = r.shape[1] * scale
            h = r.shape[0] * scale
            x = margin + max(0.0, (content_w - w) / 2)
            page.insert_image(pymupdf.Rect(x, y, x + w, y + h),
                              filename=paths[idx], keep_proportion=True)
            y += h + 14
        if notes and pi == len(layouts) - 1:
            page.insert_text((margin, A4_H - 30), '；'.join(notes[:3]),
                             fontsize=8, fontname='china-s', color=(0.45, 0.45, 0.45))
        page.insert_text((A4_W / 2 - 18, A4_H - 22),
                         '%d / %d' % (pi + 1, len(layouts)),
                         fontsize=8, fontname='helv', color=(0.45, 0.45, 0.45))
    return len(layouts)


def run_scroll_engine(
    job_id: str,
    video_path: str,
    out_pdf: Path,
    region: Optional[Tuple[int, int, int, int]] = None,
    polarity: str = 'auto',
    sample_fps: float = SAMPLE_FPS,
    title: str = '',
    cancel_event: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    """在当前线程跑滚动引擎（调用方负责放进线程）。返回 summary dict。"""
    t0 = time.time()
    _set_state(job_id, state='running', progress=2.0, message='[1/4] 定位谱面 …',
               start=t0)

    def prog(pct, msg, announce=True):
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError('已取消')
        _set_state(job_id, state='running', progress=float(pct), message=str(msg))

    eng = _import_tabextract()
    source = Path(video_path)
    # 谱面定位：用户给 region 就用手动；否则自动
    manual = region is not None
    if manual:
        region = (int(region[0]), int(region[1]), int(region[2]), int(region[3]))
        conf = 1.0
        prog(10, f'[2/4] 使用手动谱区 {region}，开始扫描翻页 …')
    else:
        r, conf, _preview = eng['inspect_video'](str(source), None, cancel_event)
        region = tuple(int(v) for v in r)
        prog(10, f'[2/4] 谱区 {region}（评分 {conf:.2f}），扫描翻页 …')

    segments, actual_polarity = eng['scan_segments'](
        str(source), region, sample_fps, polarity,
        lambda m: _set_state(job_id, message=m),
        progress=lambda p, m=None, announce=True: prog(10 + 25 * p,
                                                       m or '扫描中', False),
        cancel_event=cancel_event)
    _set_state(job_id, polarity=actual_polarity, segments=len(segments))
    prog(36, '[3/4] 每页多帧合成，去除背景与播放线 …')

    frames_cache = {'source': str(source), 'region': region}

    def load_frames(seg, count=25):
        return eng['load_segment_frames'](str(source), region, seg,
                                          count=count, cancel_event=cancel_event)

    # ── 多帧合成（v3.12.2：4 线程并行）──────────────────────────────
    # clean_frames 是纯函数（不共享状态），各页独立。实测 4 线程把每页从
    # 1.58s 压到 0.79s（37 页 58s → 29s）；6 线程收益递减。
    from concurrent.futures import ThreadPoolExecutor
    import os as _os
    workers = min(4, max(1, (_os.cpu_count() or 4) // 2))
    prog(36, '[3/4] 每页多帧合成（%d 线程并行）…' % workers)
    n_seg = len(segments)
    done_count = [0]
    pages = [None] * n_seg
    records = [None] * n_seg

    def _make_page(i):
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError('已取消')
        seg = segments[i]
        frames = load_frames(seg)
        eff_eff = actual_polarity
        if eff_eff == 'auto':
            votes = [eng['infer_polarity'](frames[j])
                     for j in (0, len(frames) // 2, len(frames) - 1)]
            eff_eff = max(set(votes), key=votes.count)
        page = eng['clean_frames'](frames, eff_eff, cancel_event=cancel_event,
                                   detail_gain=1.0)
        record = {"id": i + 1, "original": seg, "segment": seg, "page": page,
                  "raw": frames[len(frames) // 2], "samples": len(frames),
                  "base_page": page, "evidence_page": page, "regions": [],
                  "recovery": None,
                  "clean_version": eng['CLEAN_VERSION'],
                  "polarity": polarity, "detail_gain": 1.0,
                  "effective_polarity": eff_eff, "revision": 0, "diagnostics": [],
                  "valid": bool(eng['staff_groups'](page))}
        return page, record

    def _on_page_done(_fut):
        done_count[0] += 1
        try:
            prog(36 + 24 * done_count[0] / max(1, n_seg),
                 '页面 %d/%d' % (done_count[0], n_seg))
        except RuntimeError:
            pass

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_make_page, i) for i in range(n_seg)]
        for i, fut in enumerate(futures):
            page, record = fut.result()
            pages[i] = page
            records[i] = record
            _on_page_done(fut)

    valid = [r for r in records if r['valid']]
    if not valid:
        raise RuntimeError('没有提取到有效谱面；请调整谱区或换用翻页引擎')

    prog(62, '[4/4] 相邻页去重拼接（含翻页补帧）…')

    # ── 桥接补帧预取（v3.12.2：4 线程并行）────────────────────────
    # 每个桥是相邻两段的独立计算（读过渡帧 + 追踪位移 + 清理），互不依赖。
    # 实测 36 个桥串行 ~66s → 4 线程 ~32s。用 pool.map 预取，之后
    # bridge_provider 只查表；某桥失败返回 None（保持原有语义）。
    bridge_cache = {}
    bridge_errors = {}

    def _prefetch_bridge(i):
        a, b = valid[i], valid[i + 1]
        pa = a.get('effective_polarity') or a['polarity']
        pb = b.get('effective_polarity') or b['polarity']
        if pa != pb:
            return i, None
        try:
            return i, eng['make_scroll_bridge'](str(source), region,
                                                a['original'], b['original'],
                                                pa, sample_fps, cancel_event)
        except Exception as exc:
            bridge_errors[i] = str(exc)
            return i, None

    if len(valid) > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i, br in pool.map(_prefetch_bridge, range(len(valid) - 1)):
                if br is not None:
                    bridge_cache[i] = br
    # bridge_provider 的 index 是「第 index 个相邻对」（i=1..n-1 对应 valid[i-1] vs valid[i]）
    # 而 _prefetch_bridge 的 i 从 0 起 → 对应关系：provider 的 index = i+1

    def bridge_provider(index, previous, current):
        return bridge_cache.get(index - 1)

    result = eng['assemble_score']([r['page'] for r in valid], None,
                                   lambda m: _set_state(job_id, message=m),
                                   cancel_event, bridge_provider,
                                   page_records=valid)
    if not result.runs:
        raise RuntimeError('拼接后没有可用谱行；请核视频是否为滚动谱')

    # ── 均匀排版（v3.12.2）──────────────────────────────────────────
    prog(90, '按谱线对齐、均匀排版 …')
    # 测实际谱线间距（stitch_state 里那个默认 21.0 不一定对）
    sps = []
    for run in result.runs:
        gg = eng['staff_groups'](run)
        if gg:
            sps.append(float(np.median(np.diff(gg[0]))))
    staff_spacing = float(np.median(sps)) if sps else float(result.staff_spacing or 21.0)

    # 每个 run 的小节单元（用于选 N 与切行；与 _build_uniform_rows 同一口径）
    _units_by_run = []
    for _ri, _run in enumerate(result.runs):
        _dummy = eng['Assembly']()
        _units_by_run.append(eng['_measure_units'](_run, _dummy, _ri))
    N = _choose_unit_count(_units_by_run, staff_spacing)

    rows, row_infos = _build_uniform_rows(result.runs, staff_spacing, N, eng)
    if not rows:
        raise RuntimeError('均匀排版失败：没有可用小节单元')
    _target, _scales = _normalize_row_widths(rows, row_infos, staff_spacing, eng)
    rows, row_tops = _staff_align_rows(rows, eng)

    doc = _pymupdf_doc()
    notes = list(result.warnings or [])[:3]
    n_pages = layout_rows_pymupdf(rows, doc,
                                  staff_spacing=staff_spacing,
                                  title=title, notes=notes,
                                  row_tops=row_tops)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    doc.set_metadata({'title': title or source.stem, 'producer': 'Tab2PDF 滚动引擎'})
    doc.save(str(out_pdf), deflate=True)

    summary = {
        'job_id': job_id,
        'measures': int(result.measures),
        'complete_measures': int(result.complete_measures),
        'score_rows': len(rows),
        'units_per_row': int(N),
        'joins': len(result.joins),
        'scroll_joins': sum(1 for j in result.joins
                            if j.get('status') == 'joined_scroll'),
        'video_pages': len(valid),
        'segments_total': len(segments),
        'polarity': actual_polarity,
        'region': list(region),
        'manual_region': manual,
        'pdf_pages': n_pages,
        'pdf': str(out_pdf),
        'warnings': list(result.warnings or []),
        'elapsed': round(time.time() - t0, 1),
        'state': 'done',
    }
    _set_state(job_id, state='done', progress=100.0, message='完成',
               summary=summary)
    # report.json 一并落盘，供「查重复」式的核对
    try:
        report = dict(summary)
        report['joins'] = [
            {k: j.get(k) for k in ('from_page', 'to_page', 'status',
                                   'scroll_pixels', 'minimum_match',
                                   'skipped_frames')}
            for j in result.joins]
        report['row_units'] = [
            {'first_unit': r0['first_unit'], 'units': r0['units'],
             'complete': r0['complete']}
            for r0 in row_infos]
        report['layout'] = {'units_per_row': int(N),
                            'staff_spacing': round(staff_spacing, 2),
                            'rows': len(rows), 'pdf_pages': n_pages}
        (out_pdf.parent / 'scroll_report.json').write_text(
            json.dumps(report, ensure_ascii=False), encoding='utf-8')
    except Exception as exc:
        print(f'[滚动] report 落盘失败：{exc}')
    return summary


def _pymupdf_doc():
    import pymupdf  # 宿主已带（pdf_render.py 在用）
    return pymupdf.open()


def start_scroll_job(
    job_id: str,
    video_path: str,
    out_pdf: Path,
    region: Optional[Tuple[int, int, int, int]] = None,
    polarity: str = 'auto',
    title: str = '',
) -> threading.Thread:
    """启动滚动引擎线程。状态写 SCROLL_STATE，前端轮询读取。"""
    cancel_event = threading.Event()
    _set_state(job_id, state='queued', progress=0.0, message='排队中',
               cancel=cancel_event)

    def runner():
        try:
            run_scroll_engine(job_id, video_path, out_pdf,
                              region=region, polarity=polarity,
                              title=title, cancel_event=cancel_event)
        except Exception as exc:
            import traceback
            tb = traceback.format_exc(limit=6)
            print(f'[滚动] 任务失败：{exc}\n{tb}')
            _set_state(job_id, state='error', progress=0.0,
                       message=f'{exc}（{tb.splitlines()[-2].strip() if len(tb.splitlines()) >= 2 else ""}）')

    th = threading.Thread(target=runner, daemon=True, name=f'scroll-{job_id[:8]}')
    th.start()
    return th


def cancel_scroll_job(job_id: str) -> bool:
    with SCROLL_LOCK:
        st = SCROLL_STATE.get(job_id)
        if not st:
            return False
        ev = st.get('cancel')
        if isinstance(ev, threading.Event):
            ev.set()
        st['state'] = 'cancelling'
        st['message'] = '正在取消 …'
        return True
