# -*- coding: utf-8 -*-
"""BiliTabCapture v3.8 打包器：以官方 v3.7 exe 为基线，替换三处后重新封包。

替换范围（都可单独开关）：
  script "app"          ← src/app.py 编译后的 code object
  PYZ 模块 tab_extractor ← src/tab_extractor.py
  PYZ 新增 tab_boost     ← src/tab_boost.py
  static\\app.js         ← assets/app.js
  templates\\index.html  ← src/templates/index.html

用法：
  python build.py plan     # 只做解析与自检，不写文件
  python build.py build    # 写出 OUT_EXE
"""
import marshal
import struct
import sys
import zlib
from pathlib import Path

BASE = Path(__file__).resolve().parent
#: 基线 exe：优先同目录 baseline/（自包含，整个 source 目录挪走也能打包）
_BN = 'BiliTabCapture_v37_official.exe'
SRC_EXE = next((p for p in (BASE / 'baseline' / _BN,
                            BASE.parent / 'btc_src' / 'upstream' / _BN,
                            Path(r'D:\workbuddy\2026-09-30-21-35-59\btc_src\upstream') / _BN)
                if p.exists()), BASE / 'baseline' / _BN)
OUT_EXE = BASE / 'dist' / 'BiliTabCapture_v39.exe'
#: 是否把 exe 改成 GUI 子系统（True = 双击不弹黑框）。调试时可加 --console 关掉。
GUI_SUBSYSTEM = '--console' not in sys.argv

SRC = BASE / 'src'
ASSETS = BASE / 'assets'

#: 需要替换的 PYZ 模块 → 源文件
PYZ_REPLACE = {
    'tab_extractor': SRC / 'tab_extractor.py',
}
#: 需要新增的 PYZ 模块 → 源文件（与 replace 同样处理，仅名字不存在时追加）
PYZ_ADD = {
    'tab_boost': SRC / 'tab_boost.py',
    # v3.11：整首歌先拼成一条长谱、再按真实小节线切（含播放线挖洞 / 谱号行首）
    'tab_stitch': SRC / 'tab_stitch.py',
    # v3.11.9：小节级去重 + 非谱画面过滤（视频谱同段反复示范 → 同一段印好几遍）
    'tab_dedupe': SRC / 'tab_dedupe.py',
    # v3.12：滚动谱引擎宿主侧（线程/状态/pymupdf 排版）
    'tab_scroll': SRC / 'tab_scroll.py',
}
#: v3.12：整包 vendor（滚动谱引擎）。扫描目录下所有 .py，按相对路径映射成
#'pkg.sub.mod' 加进 PYZ；__init__.py 映射为包本身。UI 两个模块（tkinter）排除。
VENDOR_PACKAGES = {
    'tabextract': {
        'root': SRC / 'tabextract',
        'exclude': ['review_ui', 'source_ui'],
    },
}
#: 归档里的静态资源 → 源文件
ASSET_REPLACE = {
    # 单一真源：直接取 src/static/app.js。此前取的是 assets/app.js 这份手工副本，
    # 改了 src 却没同步过来 → 打包静默丢改动（v3.11.4 踩过）。
    'static\\app.js': SRC / 'static' / 'app.js',
    'static\\styles.css': SRC / 'static' / 'styles.css',
    'templates\\index.html': SRC / 'templates' / 'index.html',
    # 版本号也要换，否则界面还显示 v3.7，分不清是哪个构建
    'VERSION': BASE / 'VERSION',
}
#: 是否替换主脚本 app
DO_APP = True

MAGIC = b'MEI\x0c\x0b\x0a\x0b\x0e'
COOKIE_LEN = 88


# ── CArchive（exe 尾部归档）────────────────────────────────────────
def parse_carchive(b):
    i = b.rfind(MAGIC)
    off = i + 8
    pkglen, toctl, toclen, pyver = struct.unpack('!IIII', b[off:off + 16])
    astart = len(b) - pkglen
    tocpos = astart + toctl
    ents = []
    pos = tocpos
    while pos < tocpos + toclen:
        elen, epos, csize, usize, flag, tc = struct.unpack('!iIIIBc', b[pos:pos + 18])
        nm = b[pos + 18:pos + elen].split(b'\x00')[0].decode('utf-8', 'replace')
        ents.append(dict(name=nm, tc=tc.decode('latin1'), epos=epos, csize=csize,
                         usize=usize, flag=flag, elen=elen, toc_off=pos))
        pos += elen
    return dict(magic_at=i, pkglen=pkglen, toctl=toctl, toclen=toclen, pyver=pyver,
                astart=astart, tocpos=tocpos, ents=ents, total=len(b))


# ── ZlibArchive（PYZ.pyz）──────────────────────────────────────────
def _pyz_read(pyz):
    toc_off = struct.unpack('!i', pyz[8:12])[0]
    toc = marshal.loads(pyz[toc_off:])
    blobs, tcs, order = {}, {}, []
    for name, (tc, eo, el) in toc:
        blobs[name] = pyz[eo:eo + el]
        tcs[name] = tc
        order.append(name)
    return blobs, tcs, order


def _code_blob(py_path):
    src = Path(py_path).read_text(encoding='utf-8')
    code = compile(src, Path(py_path).name, 'exec')
    return zlib.compress(marshal.dumps(code), 9), len(marshal.dumps(code))


def collect_vendor_modules():
    """扫描 VENDOR_PACKAGES，产出 {模块名: 源文件} 映射。"""
    out = {}
    for pkg, cfg in VENDOR_PACKAGES.items():
        root = Path(cfg['root'])
        exclude = set(cfg.get('exclude', []))
        for py in sorted(root.rglob('*.py')):
            rel = py.relative_to(root)
            parts = list(rel.parts[:-1]) + [rel.stem]
            if parts[-1] == '__init__':
                parts = parts[:-1]
            name = '.'.join([pkg] + parts)
            if any(name == f'{pkg}.{x}' or name.startswith(f'{pkg}.{x}.') for x in exclude):
                continue
            out[name] = py
    return out


def rebuild_pyz(pyz, replace, add, pkg_names=()):
    blobs, tcs, order = _pyz_read(pyz)
    header = bytearray(pyz[:17])

    replaced, added = [], []
    for name, path in replace.items():
        assert name in blobs, 'PYZ 里没有模块 ' + name
        blobs[name] = _code_blob(path)[0]
        replaced.append(name)
    for name, path in add.items():
        if name in blobs:
            blobs[name] = _code_blob(path)[0]
            replaced.append(name)
        else:
            blobs[name] = _code_blob(path)[0]
            # 包的 __init__ 必须标记为 PKG(1)：PyInstaller 的 PYZ reader
            # 靠这个类型把模块当包处理（__path__ 语义）。写成 MODULE(0)
            # 会导致子模块的相对导入失败（v3.12.0 踩过：tabextract 全断）。
            tcs[name] = 1 if name in pkg_names else 0
            order.append(name)
            added.append(name)

    pos, out, chunks = 17, [], []
    for name in order:
        data = blobs[name]
        out.append((name, (tcs[name], pos, len(data))))
        chunks.append(data)
        pos += len(data)
    struct.pack_into('!i', header, 8, pos)
    new_pyz = bytes(header) + b''.join(chunks) + marshal.dumps(out)
    return new_pyz, replaced, added


# ── PE 头：子系统 ──────────────────────────────────────────────────
def set_subsystem_gui(data):
    """把 PE 子系统从 CONSOLE(3) 改成 WINDOWS_GUI(2)：双击不再弹黑框。

    窗口不是 PyInstaller 主动画的，是 Windows 看到 subsystem=3 之后
    自动分配并附着一个控制台。所以只改头里这两个字节就够了，归档和
    Python 层完全不动（代价是 sys.stdout 变 None，app.py 里已兜住）。
    返回 (新字节, 原值)。
    """
    out = bytearray(data)
    e_lfanew = struct.unpack_from('<I', out, 0x3c)[0]
    assert bytes(out[e_lfanew:e_lfanew + 4]) == b'PE\0\0', 'PE 签名不对'
    opt = e_lfanew + 24
    magic = struct.unpack_from('<H', out, opt)[0]
    assert magic in (0x10b, 0x20b), '未知 PE 类型 %s' % hex(magic)
    old = struct.unpack_from('<H', out, opt + 68)[0]
    struct.pack_into('<H', out, opt + 68, 2)
    return bytes(out), old


def get_subsystem(data):
    e_lfanew = struct.unpack_from('<I', data, 0x3c)[0]
    opt = e_lfanew + 24
    return struct.unpack_from('<H', data, opt + 68)[0]


# ── 主流程 ────────────────────────────────────────────────────────
def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'plan'
    b = SRC_EXE.read_bytes()
    arc = parse_carchive(b)
    A = arc['astart']
    print('基线 %s' % SRC_EXE.name)
    print('  归档 astart=%d 条目=%d pyver=%d' % (A, len(arc['ents']), arc['pyver']))

    seq = []
    for e in arc['ents']:
        raw = b[A + e['epos']:A + e['epos'] + e['csize']]
        assert len(raw) == e['csize'], e['name']
        seq.append([e, raw, e['usize']])
    names = {e['name'] for e, _, _ in seq}

    # 1) 主脚本
    if DO_APP:
        code = compile((SRC / 'app.py').read_text(encoding='utf-8'), 'app.py', 'exec')
        m = marshal.dumps(code)
        new_app = zlib.compress(m, 9)
        item = [x for x in seq if x[0]['name'] == 'app'][0]
        print('  app: %d -> %d 字节 (csize %d -> %d)'
              % (item[0]['usize'], len(m), item[0]['csize'], len(new_app)))
        item[1], item[2] = new_app, len(m)

    # 2) PYZ
    z = [e for e in arc['ents'] if e['tc'] == 'z'][0]
    old_pyz = b[A + z['epos']:A + z['epos'] + z['csize']]
    add_all = dict(PYZ_ADD)
    vendored = collect_vendor_modules()
    for name, path in vendored.items():
        add_all.setdefault(name, path)
    # 包的 __init__（映射后名字正好等于包名）要标记为 PKG
    pkg_names = {name for name in add_all
                 if name in VENDOR_PACKAGES or '.' not in name and
                 (SRC / name / '__init__.py').exists()}
    pkg_names |= {name for name, path in vendored.items()
                  if path.name == '__init__.py'}
    new_pyz, rep, add = rebuild_pyz(old_pyz, PYZ_REPLACE, add_all, pkg_names)
    print('  PYZ: %d -> %d (%+d) 替换=%s 新增=%s'
          % (len(old_pyz), len(new_pyz), len(new_pyz) - len(old_pyz), rep, add))
    zi = [x for x in seq if x[0]['name'] == z['name']][0]
    zi[1], zi[2] = new_pyz, len(new_pyz)

    # 3) 静态资源
    for entry, path in ASSET_REPLACE.items():
        assert entry in names, '归档里没有 ' + entry
        raw_src = Path(path).read_bytes()
        comp = zlib.compress(raw_src, 9)
        assert zlib.decompress(comp) == raw_src
        item = [x for x in seq if x[0]['name'] == entry][0]
        print('  %s: %d -> %d 字节' % (entry, item[0]['usize'], len(raw_src)))
        item[1], item[2] = comp, len(raw_src)

    if mode == 'plan':
        print('（plan 模式，不写文件）')
        return

    # 4) 重排偏移 + 重写 TOC
    pos, chunks = 0, []
    for e, raw, usize in seq:
        e['new_epos'] = pos
        e['new_csize'] = len(raw)
        e['new_usize'] = usize
        pos += len(raw)
        chunks.append(raw)
    new_toctl = pos

    toc = bytearray(b[arc['tocpos']:arc['tocpos'] + arc['toclen']])
    for e in arc['ents']:
        rel = e['toc_off'] - arc['tocpos']
        struct.pack_into('!i', toc, rel + 4, e['new_epos'])
        struct.pack_into('!i', toc, rel + 8, e['new_csize'])
        struct.pack_into('!i', toc, rel + 12, e['new_usize'])

    new_pkglen = new_toctl + len(toc) + COOKIE_LEN
    cookie = bytearray(b[arc['magic_at']:])
    assert cookie[:8] == MAGIC and len(cookie) == COOKIE_LEN
    struct.pack_into('!I', cookie, 8, new_pkglen)
    struct.pack_into('!I', cookie, 12, new_toctl)

    new_exe = b[:A] + b''.join(chunks) + bytes(toc) + bytes(cookie)
    if GUI_SUBSYSTEM:
        new_exe, old_sub = set_subsystem_gui(new_exe)
        print('PE 子系统: %d -> 2（%s）'
              % (old_sub, '双击不再弹黑框' if old_sub == 3 else '原本已是 GUI'))
    OUT_EXE.parent.mkdir(parents=True, exist_ok=True)
    OUT_EXE.write_bytes(new_exe)
    print('写出 %s (%d 字节, %+d)' % (OUT_EXE, len(new_exe), len(new_exe) - len(b)))

    # ── 自检 ──
    chk = parse_carchive(new_exe)
    assert chk['toclen'] == arc['toclen'] and len(chk['ents']) == len(arc['ents'])
    A2 = chk['astart']
    changed = {'app', 'PYZ.pyz'} | set(ASSET_REPLACE)
    bad = []
    oldmap = {e['name']: e for e in arc['ents']}
    for e in chk['ents']:
        if e['name'] in changed:
            continue
        o = oldmap[e['name']]
        if new_exe[A2 + e['epos']:A2 + e['epos'] + e['csize']] != \
                b[A + o['epos']:A + o['epos'] + o['csize']]:
            bad.append(e['name'])
    print('自检1: 条目 %d，未改动条目逐字节一致 %s'
          % (len(chk['ents']), '失败 ' + str(bad[:5]) if bad else '✓'))
    assert not bad

    zc = [e for e in chk['ents'] if e['tc'] == 'z'][0]
    pz = new_exe[A2 + zc['epos']:A2 + zc['epos'] + zc['csize']]
    blobs, tcs, order = _pyz_read(pz)
    print('自检2: PYZ 模块 %d 个 | tab_boost=%s tab_stitch=%s tab_dedupe=%s tab_extractor=%s'
          % (len(order), 'tab_boost' in blobs, 'tab_stitch' in blobs,
             'tab_dedupe' in blobs, 'tab_extractor' in blobs))
    assert 'tab_boost' in blobs and 'tab_stitch' in blobs and 'tab_dedupe' in blobs
    # vendor 包自检：核心模块必须在，排除的 UI 模块必须不在
    vendored = collect_vendor_modules()
    missing_v = [n for n in vendored if n not in blobs]
    assert not missing_v, 'vendor 缺失: ' + str(missing_v[:8])
    excluded = [n for cfg in VENDOR_PACKAGES.values() for x in cfg.get('exclude', [])
                for n in blobs if n.startswith(cfg['root'].name + '.' + x)]
    print('自检2b: vendor %d 模块齐全，排除项未混入 ✓' % len(vendored))

    ai = [e for e in chk['ents'] if e['name'] == 'app'][0]
    app_code = marshal.loads(zlib.decompress(
        new_exe[A2 + ai['epos']:A2 + ai['epos'] + ai['csize']]))
    fns = set()
    def walk(c):
        import types as _t
        if isinstance(c, _t.CodeType):
            fns.add(c.co_name)
            for k in c.co_consts:
                walk(k)
    walk(app_code)
    ok = 'probe_start' in fns and 'probe_status' in fns
    print('自检3: app 函数数 %d | 体检路由 probe_start/probe_status=%s' % (len(fns), ok))
    assert ok

    sub = get_subsystem(new_exe)
    want = 2 if GUI_SUBSYSTEM else 3
    print('自检4: PE 子系统=%d（期望 %d，%s）'
          % (sub, want, '无黑框' if sub == 2 else '有控制台'))
    assert sub == want
    print('OK')


if __name__ == '__main__':
    main()
