# colab-minimax-h3-to-api

本仓库包含 Colab Playground 插件 `colab-minimax-h3-to-api` 的源码、预设配置、测试和打包产物

## 目录结构

- `presets.json` 定义所有内置预设
- `src/` 存放模块化源码，包括 `presets.py`、`capabilities.py`、`workflow.py`、`comfy_client.py`、`gateway.py` 和 `runner.py`。网关运行时只使用 Python 标准库
- `scripts/build_plugin.py` 校验 `presets.json`，并将源码打包为根目录的 `plugin.toml` 和自包含单文件 `worker.py`。两份产物分别受 64 KiB 和 512 KiB 上限约束
- `plugin.toml` 与 `worker.py` 由构建脚本生成，不要手改。修改 `src/` 或 `presets.json` 后必须重新运行构建脚本

## 常用命令

```bash
python3 scripts/build_plugin.py
python3 -m unittest discover -s tests -v
python3 worker.py --gateway-only --comfy-url <url> --port <port> --work-dir <dir> --preset <id>
```

## 维护约束

- 新增或调整内置预设时只修改 `presets.json`，模型来源字段保持 `hf://` 或 `drive://` 格式，改完后运行构建脚本并跑通全部测试
- 保持网关默认不设单任务墙钟超时，即 `task_timeout_s = 0`，手动中断走 `POST /_admin/interrupt`
- 任意 `mm_file://` 引用缺失时返回 HTTP 400、业务码 `2013` 和 `"file not found"`，不要在错误消息中包含具体的 `mm_file://` ID
