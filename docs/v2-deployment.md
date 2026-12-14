# Yui-Core v2 部署与运维速查 (`v2-deployment`)

本文面向 **Debian Linux 1GB 内存 VPS** 生产部署与日常运维。所有敏感凭据统一使用 `<YUI_CORE_TOKEN>` 等占位符表示。

---

## 1. 旧版 v1 数据只读幂等迁移

若你已有 v1 桌面版历史数据（`data/yui_core.db`、`data/chat_history.db`、`data/reminders.db`、`data/webui_config.json`、`data/token_usage/`），可通过迁移命令以**只读方式**导入单库 `data/yui_kernel.db`（写有 `schema_migrations` 幂等标记，重复执行不会产生重复记录）：

```bash
# 1) 先演练统计待迁移数量（不修改或创建目标库）
python -m kernel.storage.migrate \
  --legacy-dir data \
  --target-db data/yui_kernel.db \
  --user-id owner \
  --persona-id persona_e6ed39b6 \
  --timezone Europe/Madrid \
  --dry-run

# 2) 确认无误后执行正式迁移
python -m kernel.storage.migrate \
  --legacy-dir data \
  --target-db data/yui_kernel.db \
  --user-id owner \
  --persona-id persona_e6ed39b6 \
  --timezone Europe/Madrid
```

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--legacy-dir` | `data` | v1 数据目录（只读打开，不会修改原文件）。 |
| `--target-db` | `data/yui_kernel.db` | v2 目标 SQLite WAL 单库路径。 |
| `--user-id` | `owner` | 历史消息、记忆、情绪与提醒归属的用户 ID。 |
| `--persona-id` | `persona_e6ed39b6` | 目标主角色 ID（若旧配置未指定则作为默认角色）。 |
| `--timezone` | `Europe/Madrid` | 用户默认时区。 |
| `--dry-run` | 关闭 | 仅统计各表可读记录数，不落盘写入。 |

迁移完成并核对后，只需将生成好的 `data/yui_kernel.db` 通过安全通道上传至服务器对应 `data/` 目录（无需拷贝旧版 `*.db`）。

---

## 2. Debian 1GB VPS 安装与 `systemd` 上线

### 2.1 初始化目录与虚拟环境

```bash
# 以部署用户或 root 在服务器执行（路径可按需调整）
mkdir -p /opt/yui-kernel/data
cd /opt/yui-kernel

# 拉取重构分支代码后创建隔离虚拟环境
git clone -b refactor/v2-headless-kernel <YOUR_REPO_URL> /opt/yui-kernel
python3 -m venv /opt/yui-kernel/.venv
/opt/yui-kernel/.venv/bin/pip install --upgrade pip
/opt/yui-kernel/.venv/bin/pip install -r /opt/yui-kernel/requirements-kernel.txt

# 生成运行环境变量并收紧权限
cp /opt/yui-kernel/.env.kernel.example /opt/yui-kernel/.env
chmod 600 /opt/yui-kernel/.env
```

编辑 `/opt/yui-kernel/.env` 时重点核对以下条目：

```dotenv
YUI_HOST=127.0.0.1
YUI_PORT=8100
YUI_CORE_TOKEN=<YUI_CORE_TOKEN>
YUI_DB_PATH=data/yui_kernel.db
YUI_TIMEZONE=Europe/Madrid
YUI_DEFAULT_USER_ID=owner
YUI_DEFAULT_PERSONA_ID=persona_e6ed39b6

# 24/7 防烧钱熔断
YUI_SCHEDULER_ENABLED=true
YUI_BG_ALLOWED_USERS=owner
YUI_BG_ACTIVE_WINDOW_HOURS=24
YUI_BG_LLM_DAILY_LIMIT=40

# 模型配置（示例为 DeepSeek，兼容任何 OpenAI 格式）
LLM_API_KEY=<YOUR_LLM_API_KEY>
LLM_BASE_URL=https://api.deepseek.com
LLM_MODEL=deepseek-chat
```

### 2.2 配置 `systemd` 托管（含 1G 内存保护）

仓库已提供模板 [`deploy/yui-kernel.service`](../deploy/yui-kernel.service)。复制到系统目录后，**务必根据你的实际路径与运行用户修改 `User`、`Group`、`WorkingDirectory`、`EnvironmentFile`、`ExecStart` 与 `ReadWritePaths`**：

```bash
cp /opt/yui-kernel/deploy/yui-kernel.service /etc/systemd/system/yui-kernel.service
# 例如若部署在 /opt/yui-kernel 且使用 yui 用户（或 root）：
#   User=yui / Group=yui
#   WorkingDirectory=/opt/yui-kernel
#   EnvironmentFile=/opt/yui-kernel/.env
#   ExecStart=/opt/yui-kernel/.venv/bin/python -m uvicorn kernel.app:app --host 127.0.0.1 --port 8100 --workers 1 --proxy-headers --timeout-keep-alive 30
#   ReadWritePaths=/opt/yui-kernel/data
nano /etc/systemd/system/yui-kernel.service
```

> **重要**：
> - 保持 `--workers 1`（内存占用仅约 60~80MB，同时避免多进程争抢内存状态、事件总线与调度锁）。
> - `MALLOC_ARENA_MAX=2`、`MemoryHigh=180M`、`MemoryMax=256M` 可防止 glibc 内存碎片化并保护同机运行的其他服务。
> - 默认监听 `127.0.0.1:8100`，公网流量请通过 Nginx/Caddy TLS 反向代理，或在客户端走内网/SSH 隧道访问。

启动并设置开机自启：

```bash
systemctl daemon-reload
systemctl enable --now yui-kernel
systemctl status yui-kernel --no-pager
curl -fsS http://127.0.0.1:8100/health
```

---

## 3. 日常运维速查命令

### 查看状态、实时日志与内存占用

```bash
systemctl status yui-kernel --no-pager
journalctl -u yui-kernel -n 50 --no-pager
journalctl -u yui-kernel -f

# 进程 RSS 内存与整机可用内存
ps -o pid,rss,vsz,comm -p "$(systemctl show -p MainPID --value yui-kernel)"
free -h
```

### 安全在线备份 WAL 数据库

SQLite 在 WAL 模式下存在 `-wal` / `-shm` 文件，切勿直接对运行中的库简单覆盖拷贝；请使用 SQLite 在线备份命令生成一致性快照：

```bash
mkdir -p /opt/yui-kernel/backups
sqlite3 /opt/yui-kernel/data/yui_kernel.db \
  ".backup '/opt/yui-kernel/backups/yui_kernel_$(date -u +%Y%m%d_%H%M%S).db'"
```

### 热更新人设提示词（免重启生效）

```bash
curl -fsS -X PATCH "http://127.0.0.1:8100/v1/personas/persona_e6ed39b6" \
  -H "Authorization: Bearer <YUI_CORE_TOKEN>" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "零源",
    "system_prompt": "<UPDATED_SYSTEM_PROMPT>",
    "existence_mode": "digital_ai"
  }'
```

### 查看 Token 用量与后台防烧钱熔断状态

```bash
curl -fsS "http://127.0.0.1:8100/v1/usage?scope=day&user_id=owner" \
  -H "Authorization: Bearer <YUI_CORE_TOKEN>"
```

响应中的 `background_circuit_breaker` 会实时展示 `daily_limit`、`used_today`、`remaining`、`tripped` 与 `allowed_users`；若 `tripped=true`，仅后台自主任务暂停，前台 `/v1/chat` 与到期提醒模板推送不受影响。
