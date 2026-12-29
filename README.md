# colab-minimax-h3-to-api

这是一个 [Colab Playground](https://github.com/scarletkc/colab-playground) 插件。它在 Google Colab GPU 上通过 ComfyUI 运行 MiniMax-H3，并对外提供兼容 MiniMax Video V2 协议的视频生成接口。推荐在显存不低于 20000 MiB 的 A100 或 L4 运行时上使用

仓库根目录包含打包好的 `plugin.toml` 和单文件 `worker.py`。插件只在 Colab 运行时内执行，不需要在本机启动额外常驻进程，网关部分仅使用 Python 标准库。内置预设支持从 Hugging Face 下载公开权重，也可以通过 Google Drive 读取私有权重。实现了 MiniMax Video V2 协议的客户端，例如 [Kurobako](https://github.com/k-azv/kurobako)，无须修改源码即可接入

## 安装到 Colab Playground

在 Colab Playground 的插件页中，可以通过以下两种方式安装：

- 填写 Git 仓库地址 `https://github.com/k-azv/colab-minimax-h3-to-api`
- 克隆仓库到本地后，在插件页选择本仓库根目录

## 内置预设

| 预设 ID | 启用分区 | 采样步数 | 说明 |
| --- | --- | --- | --- |
| `official-full` | FL2VA, Ref2VA | 20 / 20 | 默认预设。使用官方 INT8 ConvRot 权重，支持 480P 和 768P，最长 15 秒 |
| `official-fl2va-only` | FL2VA | 20 | 只下载 FL2VA 权重，下载量减半。收到 Ref2VA 请求时返回 HTTP 400 和业务码 2013 |
| `official-turbo` | FL2VA, Ref2VA | 8 / 4 | 加载官方 Turbo LoRA |
| `anime2d-turbo` | FL2VA, Ref2VA | 8 / 4 | 加载官方 Turbo LoRA 和 Anime 2D 风格 LoRA，权重强度分别为 FL2VA 0.9 和 Ref2VA 0.75 |

## 插件参数与 Google Drive 私有权重

在 Colab Playground 中打开本插件后，表单提供以下配置项：

- `preset` 从下拉菜单选择上述内置预设
- `drive_preset_path` 可选，填写相对于 `MyDrive` 的 JSON 文件路径，例如 `minimax_h3/my_private_preset.json`。使用该项时需要在表单中开启 Google Drive 连接。插件会校验路径并把预设里的 `drive://` 权重拷贝到 Colab 本地 `/content/ComfyUI/models/`，不会直接从挂载盘读取
- `extra_lora` 可选，在当前预设上叠加一个额外 LoRA，支持 `drive::rel/path/to/lora.safetensors[::strength]` 或 `hf::owner/repo::filename[::strength]`
- `steps_override` 整数，默认为 `0`。填 `0` 沿用预设默认步数，填 `1` 到 `50` 覆盖所有已启用分区的采样步数
- `port` 整数，默认为 `8788`。该端口用于 Colab VM 内的网关监听，不能填 Colab 保留端口 `8080`
- `api_key` 可选。留空时网关不校验鉴权头；填写自定义密钥后，调用 `/v1/*`、`/v2/*` 和 `/_admin/*` 都必须携带相同的 `Authorization: Bearer <api_key>`

放在 Google Drive 中的自定义预设 JSON 与 [presets.json](presets.json) 中的单个预设格式一致。资产字段 `source` 支持 `hf://<owner>/<repo>/<filename>` 和 `drive://<relpath>` 两种前缀

## 接口与中断行为

网关按 FIFO 串行调度推理任务，每次只向 ComfyUI 派发一个任务。默认不设单任务墙钟超时，可以通过管理接口手动中断

- `GET /health` 返回当前预设、GPU 和队列状态。该接口不校验鉴权，也不会刷新 `$PLUGIN_HEARTBEAT`
- `POST /v1/get_voice` 响应客户端的连通性探测
- `POST /v1/files/upload` 接收参考图片、视频或音频，单个文件最大 64 MiB
- `POST /v2/video_generation` 校验能力并将任务入队。如果请求中任意 `mm_file://` 引用缺失，网关返回 HTTP 400、业务码 `2013` 和消息 `"file not found"`，让客户端一次性清理失效缓存并重传
- `GET /v2/query/video_generation/{task_id}` 返回任务状态和 `0` 到 `100` 的采样进度。进度来自 ComfyUI WebSocket 的采样节点事件，并以 `/queue` 和 `/history` 作为状态兜底
- `DELETE /v2/video_generation/{task_id}` 取消排队中的任务。任务开始运行后调用该接口会返回 HTTP 409
- `GET /v2/files/{task_id}.mp4` 以流式传输返回成片并支持 `Range`。文件已淘汰或不存在时返回 HTTP 410
- `POST /_admin/interrupt` 中断当前正在执行的 ComfyUI 任务并将该任务标记为失败

## 接入 Kurobako

1. 在 Colab Playground 中启动本插件，等状态变为 `ready` 后开启 `minimax-api` 端点转发，默认映射到本机 `http://127.0.0.1:8788`
2. 在 Kurobako 的 MiniMax 提供商设置中，将 `BaseURL` 设为 `http://127.0.0.1:8788`
3. 填写 Kurobako 的 API Key。如果启动插件时表单中的 `api_key` 留空，这里填任意非空字符串即可，例如 `local`。如果表单中填写了自定义密钥，这里填相同密钥
4. 在画布中选择 `MiniMax-H3`，分辨率选 `480P` 或 `768P`，时长选 `4` 到 `15` 秒。提交当前预设未启用的模式或不支持的参数时，网关立即返回明确错误并让节点解除锁定

## 开发与测试

```bash
python3 scripts/build_plugin.py
python3 -m unittest discover -s tests -v
python3 worker.py --gateway-only --comfy-url http://127.0.0.1:8188 --port 8788 --work-dir ./gateway_work --preset official-full
```

## 许可与声明

本仓库源代码使用 GNU Affero General Public License v3.0 许可开源，全文见 [LICENSE](LICENSE)。仓库不包含 ComfyUI 源码或任何模型权重。运行时下载的 ComfyUI、MiniMax-H3 模型权重及社区 LoRA 各自遵循其上游许可协议，包括 MiniMax-H3 Community License Agreement。请仅搭配自有 Google Colab 付费算力供个人使用，并遵守 Google Colab 服务条款
