# colab-minimax-h3-to-api

本仓库是独立的 `colab-playground` 插件仓库（`id = "colab-minimax-h3-to-api"`），不存放其他项目代码

## 目录约定
- `presets.json`：内置预设的唯一真源
- `src/`：源码模块（`presets`, `capabilities`, `workflow`, `comfy_client`, `gateway`, `runner`），网关运行时仅使用 Python 标准库
- `scripts/build_plugin.py`：校验 `presets.json` 并生成根目录 `plugin.toml`（<= 64 KiB）与自包含 `worker.py`（<= 512 KiB）
- `plugin.toml`、`worker.py`：生成产物，勿直接手改，变更源码或预设后重新运行 `build_plugin.py`

## 构建与测试命令
- 构建：`python3 scripts/build_plugin.py`
- 测试：`python3 -m unittest discover -s tests -v`
- 本地调试网关：`python3 worker.py --gateway-only --comfy-url <url> --port <port> --work-dir <dir> --preset <id>`

## 约束
- 新增预设只编辑 `presets.json`（保留 `hf://` 或 `drive://` 规范），随后重跑 `build_plugin.py` 与测试
- 保持网关无默认墙钟硬超时（`task_timeout_s = 0`），通过 `POST /_admin/interrupt` 提供手动取消
- 任意 `mm_file://` 缺失时保持 `400 / 2013 / "file not found"`，不得在报错文本中写出具体 `mm_file://` ID
