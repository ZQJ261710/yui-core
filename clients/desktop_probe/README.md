# Yui-Core Windows Desktop Probe

独立、轻量的 Windows 桌面感知客户端插件，与云端 `kernel/` **零代码耦合**，仅通过标准库 `urllib.request` 向云端 `POST /v1/perception/desktop` 上报状态。

## 特性

- **低开销轮询**：默认每 `5s` 检查前台进程、窗口标题及 `GetLastInputInfo` 键鼠空闲时长。
- **变更即报 + 静态心跳**：状态/窗口变化立即上报，无变化时默认每 `60s` 发送一次保活心跳。
- **本地隐私脱敏**：内置无痕浏览器、密码管理器、网银/验证码等黑名单（可通过 `privacy_blocklist_extra` 扩展），支持 `mask`（脱敏为隐私模式，原标题不离开本机）与 `skip`（直接跳过）。
- **断连静默退避**：云端不可达或超时时自动指数退避重试，绝不弹窗或崩溃。

## 安装与配置（Windows）

```powershell
cd clients\desktop_probe
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item config.example.json config.json
```

编辑 `config.json`（已被 `.gitignore` 忽略）：

- `server_url`：云端网关地址（例如 `https://<YOUR_DOMAIN>` 或内网测试地址 `http://127.0.0.1:8100`）
- `token`：与云端 `.env` 一致的 `<YOUR_YUI_CORE_TOKEN>`
- `user_id` / `persona_id`：目标用户（默认 `owner`）与角色（默认 `default`）

## 运行与后台常驻

单次联调验证：

```powershell
.\.venv\Scripts\python.exe probe.py --once
```

前台运行或使用 `pythonw.exe` 无窗口后台常驻：

```powershell
.\.venv\Scripts\pythonw.exe probe.py --quiet
```
