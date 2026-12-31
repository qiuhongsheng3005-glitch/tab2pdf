# 谱转PDF · BiliTabCapture 改造版

把视频里的**动态六线谱**变成干净的 A4 PDF——吉他/贝斯学习者不用再暂停截图拼图了。

支持两种谱型，界面自动引导：

| | 翻页谱 | 滚动谱 |
|---|---|---|
| 什么样的视频 | 一屏一页切换的教学视频 | 谱面横向滑动/原地滚动，或整屏只有高亮在走 |
| 流程 | 框选谱条 → 自动截图 → 检查 → 排版 PDF | 框选谱面 → 一键生成（自动定位/拼接/排版） |
| 典型来源 | 教学机构课件、GuitarPro 演示视频 | 民间动态谱、乐队总谱演示 |

![第2步：选谱型与框选](docs/images/02_pageflow.png)

## 特性

- **滚动谱一站式**：自动定位谱面 → 逐屏去重拼接 → 相邻页补帧连接 → 按谱线对齐均匀排版成 A4。37 屏/255s 的视频实测约 100 秒出片（多线程合成 + 解码流水线）
- **乐队谱单轨提取**：预览画面里直接拖白框，可以只框吉他那条谱——上下左右都支持，贝斯/鼓/唱谱同理
- **和弦名保护**：手动谱区自动外扩（上 15%/下 8%，双重上限），谱线上方的和弦名、技巧标注不会被裁掉
- **干净排版**：相邻页自动补帧连接接缝；每行固定小节数自动均分（不硬凑残行）；行高按谱线对齐统一
- **翻页谱全流程**：自动匹配采样参数、逐屏截图、小节线切分、去重、A4 排版
- **纸色归一**：不同时段截图纸色偏黄/偏白，导出前自动拉回纯白
- **B站源**：粘贴 BV 号直接拉高清流（也可用本地视频文件）

## 快速开始

### Windows exe（推荐普通用户）

1. 下载 Release 里的 `BiliTabCapture.exe`（单文件，约 97MB）
2. 双击运行，约 10~15 秒后浏览器自动打开界面
3. 粘贴 B 站链接或选择本地视频 → 按界面引导走

### 从源码运行

```bash
# Python 3.13
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python src/app.py
```

### 从源码打包

```bash
cd source
python build.py build    # 需要 Python 3.13 + PyInstaller
```

## 使用提示

- **谱面位置不对？** 直接在预览画面里拖白框——拖完自动生效（滚动谱），上下左右都可调
- **担心裁掉和弦名？** 引擎会自动外扩谱区，正常拖框即可
- **重复小节**（教学视频反复示范同一段）：第 4 步「消除重复小节」默认开启
- **黑框问题不存在了**：关闭浏览器不会杀掉服务，退出请点右上角「退出程序」
- **重复双击**只会复用已运行的实例

## 许可

本项目代码以 [MIT](LICENSE) 发布。

第三方组件与历史来源见 [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md)（TabCapture、
guitar-tab-extractor、score_capture 的许可与重写说明、PyMuPDF 的 AGPL 注意事项）。

## 致谢

- [santiRostan/TabCapture](https://github.com/santiRostan/TabCapture) —— 项目框架与截图算法的起点
- [Carrot-shreds/score_capture](https://github.com/Carrot-shreds/score_capture) —— 早期小节线检测的参考（现已重写）
- [y1ng-h0ng/guitar-tab-extractor](https://github.com/y1ng-h0ng/guitar-tab-extractor) —— 滚动谱引擎（`tabextract/` vendor 包）

## 使用范围

本工具只整理视频画面中**已经可见的谱面内容**，用于个人学习练习。
请仅处理你本人拥有、已获授权或在平台规则下可合法处理的内容。
很多 UP 主靠卖谱获得合理收益——请尊重创作者，不要用本工具替代购买付费谱面。