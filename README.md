# colab-minimax-h3-to-api

[Colab Playground](https://github.com/scarletkc/colab-playground) 插件：在 Google Colab GPU（推荐 A100 / L4，显存 >= 20000 MiB）上通过 ComfyUI 部署可切换的 MiniMax-H3 模型预设（支持 Hugging Face 公开权重与 Google Drive 私有权重），并对外提供兼容 MiniMax Video V2 协议的视频生成接口（可直接接入 [Kurobako](https://github.com/k-azv/kurobako) 等客户端，无需改动客户端源码）

仓库根目录直接提供打包好的 `plugin.toml` 与自包含单文件 `worker.py`，零本机常驻进程，网关侧仅依赖 Python 标准库

## 安装到 Colab Playground

- **Git URL 安装（推荐）**：在 Colab Playground 的插件页面填入本仓库地址 `https://github.com/k-azv/colab-minimax-h3-to-api`
- **本地文件夹安装**：克隆本仓库后，在 Colab Playground 插件页面选择本仓库根目录

## 内置预设

| 预设 ID | 分区 | 步数 | 说明 |
| --- | --- | --- | --- |
| `official-full` | FL2VA + Ref2VA | 20 / 20 | 默认预设，官方 INT8 ConvRot 权重，支持 480P / 768P，最长 15s |
| `official-fl2va-only` | 仅 FL2VA | 20 | 下载量减半，仅支持文生/首尾帧，Ref2VA 请求将被严格拒绝（400 / 2013） |
| `official-turbo` | FL2VA + Ref2VA | 8 / 4 | 官方 Turbo LoRA 加速预设 |
| `anime2d-turbo` | FL2VA + Ref2VA | 8 / 4 | 官方 Turbo LoRA + Anime 2D 风格 LoRA（FL2VA 0.9 / Ref2VA 0.75） |

## 表单参数与 Google Drive 私有权重

在 Colab Playground 中点击本插件后会弹出配置表单，各项含义如下：

- **模型预设（`preset`）**：下拉选择内置模型预设
- **Google Drive 预设 JSON 路径（`drive_preset_path`，可选）**：填写相对于 `MyDrive` 的 JSON 路径（如 `minimax_h3/my_private_preset.json`），需同时在表单中打开 Google Drive 连接开关；预设中所有 `drive://...` 权重都会先安全校验并拷贝到 Colab 本地 `/content/ComfyUI/models/...`，不直接从挂载盘加载
- **额外叠加 LoRA（`extra_lora`，可选）**：支持 `drive::rel/path/to/lora.safetensors[::strength]` 或 `hf::owner/repo::filename[::strength]`
- **采样步数覆盖（`steps_override`，默认 `0`）**：整数，`0` 表示使用预设默认步数，`1..50` 覆盖所有启用分区
- **VM 上的网关端口（`port`，默认 `8788`）**：网关端口，不可为 `8080`（Colab 保留端口）
- **API 密钥（`api_key`，可选）**：留空时网关不校验密钥；若填写了自定义密钥，则调用 `/v1/*`、`/v2/*`、`/_admin/*` 均需携带相同的 `Authorization: Bearer <api_key>`

自定义 Drive 预设 JSON 结构与 [presets.json](presets.json) 中的单项一致，`source` 支持 `hf://<owner>/<repo>/<filename>` 与 `drive://<relpath>`

## 接口与超时策略

- `GET /health`：无需鉴权，不刷新 `$PLUGIN_HEARTBEAT`
- `POST /v1/get_voice`：账号连通性探测
- `POST /v1/files/upload`：预上传参考媒体（最大 64 MiB）
- `POST /v2/video_generation`：提交任务（任意 `mm_file://` 缺失时统一返回 `400 / 2013 / "file not found"`，触发客户端自动清理缓存并重传）
- `GET /v2/query/video_generation/{task_id}`：查询实时步数进度（`0..100`，来自 ComfyUI WebSocket，`/queue` 与 `/history` 权威兜底）
- `DELETE /v2/video_generation/{task_id}`：取消排队中任务（运行中返回 `409`）
- `GET /v2/files/{task_id}.mp4`：流式下载，支持 `Range`，已淘汰或缺失返回 `410`
- `POST /_admin/interrupt`：手动打断当前运行任务（默认不设硬编码单任务超时，`task_timeout_s = 0`）

## 接入 Kurobako

1. 在 Colab Playground 中启动本插件，等待状态变为 `ready` 后开启 `minimax-api` 端点端口转发（默认转发到本机 `http://127.0.0.1:8788`）
2. 在 Kurobako 中配置 MiniMax Provider：`BaseURL` 填 `http://127.0.0.1:8788`
3. **API Key 填写规则**：
   - 如果启动插件时表单里的 **「API 密钥（可选）」留空**：在 Kurobako 的 API Key 栏**随便填任意非空字符串**（例如 `local`）即可
   - 如果启动插件时表单里**填写了自定义密钥**：在 Kurobako 中填写**完全一致的密钥**
4. 在画布中选用 `MiniMax-H3`，分辨率选 `480P` 或 `768P`、时长 `4..15s`（不支持的参数组合或未启用的模式会立即返回明确错误并解锁节点）

## 开发与验证

```bash
python3 scripts/build_plugin.py
python3 -m unittest discover -s tests -v
python3 worker.py --gateway-only --comfy-url http://127.0.0.1:8188 --port 8788 --work-dir ./gateway_work --preset official-full
```

## 许可与声明

- 本仓库源代码以 **GNU Affero General Public License v3.0 (AGPL-3.0)** 许可开源，详见 [LICENSE](LICENSE)
- 本仓库不包含任何模型权重或 ComfyUI 源码；运行时拉取的 ComfyUI、MiniMax-H3 模型权重及社区 LoRA 均分别遵循各自上游许可（含 MiniMax-H3 Community License Agreement）
- 请仅使用自有 Google Colab 付费算力供个人使用，并遵守 Google Colab 服务条款
