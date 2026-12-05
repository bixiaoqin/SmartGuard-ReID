# SmartGuard-ReID 前端改造任务书（交给 Kimi 执行）

> 用法：把本文件全文作为任务提示发给 Kimi，要求它按"绝对不能改"清单执行，
> 完成后用"验收标准"自检。改动范围只限于【允许修改】部分。

## 一、项目背景

`D:\Projects\SmartGuard-ReID` 是一个大创项目的行人重识别（ReID）Web 原型：
Flask 后端 + Jinja 模板 + 原生 JS，四个页面（落地页 / 比对分析功能页 / 算法解析 / 关于我们），
已有深色科技风主题。任务：**在保持后端契约和关键前端机制不变的前提下，优化/美化前端界面**。

本地运行方式：

```bash
conda activate reid
python app.py        # 浏览器打开 http://127.0.0.1:5000（本地无 sharecode 参数，属正常）
python tests/test_app.py   # 全链路回归测试，必须 5/5 通过
```

## 二、绝对不能改（改动这些会破坏系统或线上部署）

### 1. 后端与引擎代码（一个字都不能动）
- `app.py`：所有路由（`/`、`/compare`、`/algo`、`/about`、`/frame`、`/select`、`/upload`、`/cache/<name>`）
  与各接口的 JSON 字段名（`key`/`frame_no`/`image`/`boxes`、`rank_list`/`results`/`gallery`、`error`）
- `config.py`、`stream.py`、`detector.py`、`extractor.py`、`retrieve.py`、`scripts/` 全部
- `requirements.txt`、`requirements-deploy.txt`
- `tests/test_app.py`（如果页面断言真的需要改，只允许改第 1 步的页面文案断言，流程步骤不许动）

### 2. 前端三件"保命机制"（删掉任何一个线上就会全站 403）

线上部署在云平台网关后面，**网关要求所有请求 URL 必须带 `?sharecode=...`，否则返回 403**，
而且**网关转发请求给 Flask 之前可能把该参数剥掉**（服务端模板看不到它）。所以：

- `templates/base.html` 头部的 `document.write('<link rel="stylesheet" href="/static/style.css' + window.location.search + '">')`
  ——CSS 必须由浏览器端拼接 URL 加载，**不能改回普通 `<link>` 标签**
- `templates/base.html` 底部两个 `document.write('<script src="/static/main.js' + ...)`——同上，
  JS 文件也必须浏览器端拼 URL 加载
- `static/main.js` 里的 `withQS(path)` 函数——所有 fetch 请求（`/frame`、`/select`、`/upload`）
  和动态图片 URL（抓帧图、rank list 图）**必须**经 `withQS()` 包装
- `static/main.js` 里 `DOMContentLoaded` 时给站内 `<a href^="/">` 导航链接追加 `location.search`
  的代码块——不能删
- `templates/base.html` 首行的 `<!-- build: ... -->` 注释保留（用于确认线上版本）

### 3. 页面元素 ID 约定（main.js 靠这些 ID 找元素，改名即坏）

`videoSel`、`seek`、`grabBtn`、`frameArea`、`frameImg`、`boxBtns`、`imgFile`、`uploadForm`、
`rankImg`、`resultTable`、`resultArea`、`status`、`toast`、`starfield`

### 4. 接口调用格式（main.js 的请求体不许变）
- 抓帧：`POST /frame`，JSON `{video, seek}` → 响应 `{key, frame_no, image, boxes[{index,bbox,conf}]}`
- 框选：`POST /select`，JSON `{key, bbox}` → 响应 `{gallery, rank_list, results[{rank,similarity,file}]}`
- 上传：`POST /upload`，FormData 字段名 `image`
- `compare.html` 的 Jinja 变量 `{% for v in videos %}` 保留

## 三、允许修改的范围

- `templates/base.html`、`index.html`、`compare.html`、`algo.html`、`about.html`（结构与文案可调，
  但第二节的机制和 ID 必须原样保留）
- `static/style.css`（可整体重写配色/布局/动效）
- `static/stars.js`（星空粒子，可调可换）
- `static/main.js` 仅限**展示层**（状态提示文案、结果渲染方式、动画），网络请求逻辑与 ID 引用不动

## 四、设计要求（深色科技风，参照已有风格延续）

- 配色：深海军蓝底（#081527~#0d2140 渐变）、青蓝高亮 #4fc3f7、正文 #e8f1fb、
  次要文字 #8fa6c0、白色胶囊按钮
- 四个页面导航共用 base.html：RE-ID SYSTEM logo + 项目介绍/比对分析/算法解析/关于我们 + 登录/注册（toast 提示"演示版暂未开放"，不做真登录）
- 比对分析页是核心功能页：入口A（视频下拉 + 起始秒数 + 抓帧按钮 → 画面点击行人 → 结果），
  入口B（上传图片 → 检索），结果区（rank list 图 + 表格）。布局要突出画面和结果，
  操作控件聚拢、说明文字弱化
- 移动端可用（手机访问是重要场景），窄屏断点约 760px
- 不引入任何构建工具/框架依赖：纯 HTML + CSS + 原生 JS，不装 npm 包

## 五、验收标准（完成前必须逐项自检）

1. `python tests/test_app.py` 全链路 5/5 通过（说明后端契约和元素 ID 没被破坏）
2. `GET /`、`/compare`、`/algo`、`/about`、`/static/style.css`、`/static/main.js` 均 200
3. 用无头 Chrome 截图核验四页视觉：
   `chrome.exe --headless=new --screenshot=页面.png --window-size=1280,900 http://127.0.0.1:5000/`
4. `GET /?sharecode=TEST123` 的返回 HTML 中，`document.write` 静态资源注入与
   `build:` 注释仍在；`href="/compare?sharecode=TEST123"` 形式的导航链接正常
5. `git status` 中被修改的文件只在"允许修改"清单内
