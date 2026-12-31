# THIRD-PARTY NOTICES / 第三方组件声明

本项目在开发过程中使用、参考或派生了以下开源项目。各组件的许可与出处如下。
若发现遗漏，请提交 issue，我们会补上。

## 1. BiliTabCapture（本项目的前身基线）

- 来源：BiliTabCapture v3.7（本地基线 `upstream_v3.7_src/`，其上游为
  [santiRostan/TabCapture](https://github.com/santiRostan/TabCapture)）
- 许可：上游仓库未附带 LICENSE 文件；本项目在 v3.12.9 中已将所有可追溯的
  第三方移植代码（见第 3 条）重写为自研实现，其余基线代码按 MIT 随本项目发布。
- 若你是上述上游的作者、认为本项目对您代码的使用方式不妥，请提交 issue，
  我们会妥善处理（补充声明、调整实现或移除）。

## 2. guitar-tab-extractor（滚动谱引擎，vendor 为 `tabextract/` 包）

- 来源：<https://github.com/y1ng-h0ng/guitar-tab-extractor>
- 许可：MIT License（完整文本见 `tabextract/LICENSE`）
- 使用方式：整包 vendor（21 个模块），滚动谱引擎按原样调用其
  定位/扫描/多帧合成/拼接流水线；本项目对其的本地修改为
  `pdfout.py` 的 reportlab 惰性导入。

## 3. score_capture（小节线检测的历史来源，已重写）

- 来源：<https://github.com/Carrot-shreds/score_capture>
- 许可：GPL-3.0
- 说明：项目前身 BiliTabCapture v3.7 的 `tab_extractor.py` 中有一段
  「移植自 score_capture_ref 的 image_process.py」的小节线检测代码。
  **本项目的 v3.12.9 版本已将这段代码完全重写**（判据来自本项目
  tab_stitch 的实测标定，见 `tab_extractor.py` 小节线检测一节的说明），
  当前发布版本不再包含任何 score_capture 代码，因此可以按 MIT 发布。
  此条目作为历史来源的诚实记录保留。

## 4. 运行时依赖（pip 安装，随打包进入 exe）

| 组件 | 用途 | 许可 |
| --- | --- | --- |
| OpenCV (opencv-python-headless) | 视频解码、图像处理 | Apache-2.0 |
| numpy | 数值计算 | BSD-3-Clause |
| Pillow | 图像读写/排版 | MIT-CMU |
| Flask + Werkzeug | 本地 Web 界面 | BSD-3-Clause |
| curl_cffi | B 站视频信息读取（模拟浏览器 TLS） | MIT |
| pymupdf (PyMuPDF) | PDF 排版与渲染 | AGPL-3.0 / 商业双许可 |
| reportlab（滚动谱备选排版后端） | PDF 生成 | BSD-3-Clause |

> 注意：PyMuPDF 为 AGPL-3.0。本项目以 MIT 发布**本项目自己的代码**；
> 打包分发 exe 时 PyMuPDF 按其自身的 AGPL 条款随二进制分发。若你以
> 非兼容方式再分发或闭源集成，请自行评估 AGPL 义务，或联系 Artifex 购买
> 商业授权，或用 `reportlab` 后端替换（代码中已内置该路径）。

## 5. 打包工具链（仅构建时使用，不随 exe 分发）

| 组件 | 用途 | 许可 |
| --- | --- | --- |
| PyInstaller | 打包单文件 exe | GPL-2.0-or-later（引导器例外条款见其文档） |

## 使用范围声明

本工具只整理视频画面中**已经可见的六线谱内容**，用于个人学习。
请仅处理你本人拥有、已获权利人授权，或在适用法律与平台规则下可以
合法处理的内容。许多创作者通过售卖谱面获得合理收益——请尊重他们的
劳动成果，不要用本工具未经许可提取、传播或替代购买付费谱面。
