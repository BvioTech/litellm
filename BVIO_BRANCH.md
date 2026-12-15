# litellm-Bvio-CN 分支维护说明

## 国内分支

`litellm-Bvio-CN` 基于官方稳定版 `v1.113.2`，移植自 `litellm-Bvio` 提交 `5ca777772a8818606b1a8a11d589fc56520a7bf9`。网关默认按 `model_info.sort_order` 返回模型列表。AtlasCloud Responses 请求会清理该上游不接受的缓存断点字段。Bedrock、Anthropic 和 OpenRouter 的兼容行为见下文。

原厂 Jev 可以使用 `typesafe/jev-latest` 并配置 `TYPESAFE_API_KEY`。`/v1/systemone` 接受 `state` 和 `questions`，`/v1/decisions` 接受新版 `input` 格式。原有 OpenRouter 客户端可以继续在 `/v1/decisions`、`/decisions` 或 `/alpha/decisions` 提交带 `state` 的请求，模型需映射到配置过的 OpenRouter 部署。

每次推送到 `litellm-Bvio-CN`（包括合并 PR）都会触发 [Docker Build and Publish](.github/workflows/docker-publish.yml)。工作流使用 `litellm/deploy/docker/Dockerfile` 构建镜像并推送到 ECR，标签为 `litellm-bvio-cn` 和 `sha-<完整提交 SHA>`。ECR 发布角色的 OIDC 信任策略需允许国内分支。`litellm-Bvio` 分支继续使用 `litellm-bvio` 标签。

### 国内版上线前验证

手动验证要求仓库默认分支也包含支持 `workflow_dispatch` 的同名工作流。入口可用时，在 Docker Build and Publish 选择 `litellm-Bvio-CN`，勾选 `verify_only`。这个模式在 runner 上导出 amd64 镜像，核对提交 SHA，断网启动路由并读取测试部署。它只需要仓库读取权限，会跳过 AWS 登录、镜像推送和飞书通知。取消勾选将执行原有发布流程。

旧版部署清单在 `/app` 下执行 `docker/prod_entrypoint.sh --config /app/config.yaml`。镜像将这个路径链接到新版 `/app/docker-entrypoint.sh`。验证作业会按旧命令以非 root 用户启动代理，检查 `/health/liveness`、`/health/readiness` 和 `/v1/models`。在所有环境都切换到新入口前保留该链接。

发布前核对每条 Bedrock 应用推理配置的 `model_info.base_model`，在测试账号验证 Chat Completions 和 Messages 的普通、流式与工具调用。使用独立测试部署确认账号拒绝后健康副本能接管请求、其他进程能收到停用通知，并在解除停用后复测。记录新旧镜像的不可变 digest，先对少量流量观察错误率和首字延迟。

### 数据库升级与回滚

1. 升级前核对 `_prisma_migrations`，记录正在运行的影子评估任务并暂停相关写入。确认可恢复的数据库备份和时间点，在独立库演练迁移及恢复。从 `5ca77777` 的完整 161 项迁移起步，国内版会新增 108 项。实际数量以目标库记录为准。
2. 迁移后验证旧虚拟密钥、模型访问范围、停用状态、账单和影子评估记录。检查 `/model_group/info` 和聊天请求。无效的输入或输出 token 上限在模型组聚合时各自按缺失处理，原始配置不会被改写。
3. [影子评估迁移](litellm/proxy-extras/litellm_proxy_extras/migrations/20260831000000_shadow_eval_typed_targets/migration.sql) 把 `LiteLLM_ShadowEvalJob.api_key_id` 改为 `target_id`。旧客户端读取已迁移的表会失败。避免让新旧版本同时处理这类任务，回滚前先确认数据库兼容性。
4. 回滚时先停止有关写入、保留故障现场及升级后的数据。需要恢复旧表结构时，将升级前备份恢复到独立库，核对并补齐期间的账单、密钥变更和停用记录。确认旧镜像能在恢复库读取关键数据后，再按旧 digest 回切。恢复流量前复核被停用账号的权限。

### 阿里云百炼 Qwen-Omni Realtime 全双工实时语音（DashScope）

- 接入路径：`litellm/llms/dashscope/realtime/`（`handler.py`、`transformation.py`），通过 LiteLLM `/v1/realtime` WebSocket 代理对接百炼全双工实时语音模型 `dashscope/qwen3.8-omni-flash-realtime`（中国内地部署配置 `api_base: wss://<WorkspaceId>.cn-beijing.maas.aliyuncs.com/api-ws/v1/realtime`）。
- 协议适配：`DashScopeRealtimeNormalizer` 隔离处理平铺 `session.update` 映射、24kHz → 16kHz PCM16 实时降采样、默认音色重映射（`Tina`）、`turn_detection.interrupt_response` 透传、Beta/GA 事件与 `usage` 字段对齐，以及 `conversation.item.create` 客户端自定义 `item.id` 双向回填。
- 计费与元数据：在模型价格表中注册 `dashscope/qwen3.8-omni-flash-realtime`，并在 `litellm/llms/dashscope/cost_calculator.py` 中将 `realtime` / 音频计费模型路由至 `generic_cost_per_token`。

## 历史基线与维护记录（v1.100.0）

`litellm-Bvio` 基于官方稳定版 `v1.100.0`（`e4f25265704e2b2c6cf6e81be2e4c5cffff896f4`，2026-09-06 发布）

本次升级重放原有五个功能提交，补充 API 适配与回归测试，并合入远端截至 `f5e7f4ca4ed4c7537c1971fb9797c48b38d104f0` 的后续构建修复。具体比较与验证记录见 [升级评估](BVIO_UPGRADE_AUDIT.md)

镜像构建使用完整 checkout 的仓库根 `Dockerfile`，构建上下文需要包含 UI、Rust 和其他构建目录。保留 v1.100.0 的 glibc 2.44 基础镜像与 Python 3.13；UI 安装不挂载 npm cache，uv 禁止托管 Python 下载并显式使用 `/usr/bin/python3.13`

## 自动构建与镜像发布

[Docker Build and Publish](.github/workflows/docker-publish.yml) 在每次 push 到 `litellm-Bvio` 时构建根 Dockerfile，并推送 `linux/amd64` 镜像到 ECR。分支标签为 `litellm-bvio`，固定提交标签为 `sha-<完整提交 SHA>`。同分支的新 push 会取消尚未完成的旧构建，构建缓存保存在 GitHub Actions

在仓库 Settings > Secrets and variables > Actions 配置以下 Repository variables：

| 变量 | 内容 |
| --- | --- |
| `AWS_REGION` | 目标 ECR 所在区域 |
| `AWS_ROLE_ARN` | GitHub Actions 通过 OIDC 承担的 IAM role |
| `ECR_REGISTRY_ID` | 目标 ECR 的 12 位 AWS 账号 ID |
| `ECR_REPOSITORY` | ECR repository 名称，例如 `violoop/litellm` |

IAM role 的信任策略需允许本仓库 `litellm-Bvio` 分支的 GitHub OIDC 身份，权限需覆盖目标 repository 的镜像推送与读取，以及 `ecr:GetAuthorizationToken`。目标 repository 需预先存在；跨账号推送还需目标 repository policy 授权

飞书通知使用 Repository secret `FEISHU_WEBHOOK`，构建成功或失败后发送结果、提交和 Actions 链接；成功时同时发送镜像地址与 digest。未设置该 Secret 时跳过通知。Webhook 不写入源码；通知失败不改变镜像构建结果

Actions summary 保存固定提交镜像地址和 digest，可据此选择部署版本。手动触发时选择 `litellm-Bvio` 分支；工作流进入仓库默认分支后，GitHub 才会显示 `workflow_dispatch` 入口

## 保留的行为

以下结论以 `v1.100.0` 的实际代码为准

| 功能 | 本分支处理 |
| --- | --- |
| 内容过滤结束原因 | 将 `content_filter` 映射为 Anthropic `refusal`，保留相应类型 |
| 空回复诊断 | 完成流没有可见文本或工具调用时记录一次 warning，包含模型、结束原因、输出 token 数 |
| ARN 下的 adaptive thinking | application inference profile 不因无法解析模型能力而被降级为固定 thinking 预算 |
| 旧 thinking 参数 | 通过 `model_info.base_model` 识别真实模型；需要 adaptive 的模型执行转换，Claude 4.6 保留上游接受的显式 legacy 预算 |
| 高 effort 与关闭 thinking 的冲突 | 保留既有 Bvio 策略：`xhigh` / `max` 所需的 thinking 缺失或关闭时启用 adaptive；`high` 及以下尊重显式 disabled |
| 缺少 thinking 时的 effort | Anthropic Messages 桥仍转发 Bedrock 原生 `output_config.effort` |
| OpenAI 风格 reasoning_effort | 在 Claude 的真实 base model 上恢复档位，保留 Opus 5 的 `max` 和调用方显式原生字段 |
| Bedrock 账号访问拒绝 | 识别 Anthropic 账号拒绝错误，把命中的 deployment 标记 `blocked` 并在 proxy DB 持久化，同时通过 `FEISHU_WEBHOOK_URL` 告警 |

## Bedrock 账号访问拒绝与 deployment 停用

Router 对 Bedrock 的 `BadRequestError` / `PermissionDeniedError` 取上游错误的顶层 `message`，以前缀匹配识别 `Access to Anthropic models is not allowed for this account.`。三个解析细节：

- 用前缀而非整句相等，因为 Bedrock 会在同一句后追加说明（例如 `For additional access options, contact AWS Sales at ...`）
- 用前缀而非任意位置搜索，因为请求自身的 prompt 被回显进普通参数错误时不应命中
- 流式入口抛错时 body 是 bytes 的 repr（`converse_handler` 传的是 `str(response.read())`），解析前先还原，否则整条流式链路都识别不到。顶层 `message` 键大小写不敏感，AWS 两种都返过

规则容忍大小写、空白和句末句点差异，普通参数错误及其他 provider 保持既有处理

该拒绝需要 AWS 侧改动才能恢复，短 TTL 的 cooldown 只会让它冷却几秒后又被选中，因此改为停用 deployment：

1. 把 `model_info.blocked` 置为 true，这正是 `Router._filter_blocked_deployments()` 在所有选路入口已经过滤的字段，下一次选路即生效
2. 对数据库部署，路由器先核对本次请求选中的后端参数和版本，再用 `model_id`、`updated_at` 与 `blocked=false` 条件更新。更换 ARN、轮换凭据或手动解封后，旧请求不能覆盖新版本。写入成功后 config-sync 通过 Redis 按部署 ID 通知其他副本。只在 config.yaml 中定义的部署仅在当前进程停用，重载配置后恢复。
3. 通过 `FEISHU_WEBHOOK_URL` 发送告警，内容包含 deployment id、model（ARN 原文，用于定位 AWS 账号和 inference profile）、model group 和上游错误原文。只放已解析出的上游 message，不放 `str(exception)`：后者带请求上下文，可能含签名 URL 里的凭据。未配置该变量时只跳过告警，投递失败也不影响请求

首次写入发生异常时，后台依次等待 0.5、2、8 和 30 秒后重试。若仍失败或缺少版本标识，日志和已配置的飞书群会收到单独告警。此时只能确认本地停用，应核对数据库里的当前版本和各副本选路，必要时在管理界面暂停对应部署。

按 deployment 处理，不做账号级连带：同一 AWS 账号下的其他模型各自被请求到时各自命中、各自停用、各自告警。按 ARN 账号号分组只对 ARN 形态有效，省下的也只是每个模型一次失败请求

停用发生在失败回调里，fallback 路径另有一处钩子（该路径的 deployment 因 `has_logged_async_failure` 不走失败回调）。停用不改变候选列表长度，`should_retry_this_error` 统计的 `all_deployments` 保持不变，因此同一请求仍按原有 `num_retries` / retry policy 重试健康候选，两个 deployment 的模型组也能正常降级；`num_retries: 0` 时保留原错误

停用不是 cooldown，`disable_cooldowns` 与 deployment 的 `cooldown_time: 0` 不再能停用它；这两个开关只影响 cooldown 路径

本地 HTTP 服务回归覆盖 Chat Completions 和 Anthropic Messages 的流式及非流式入口：连续命中后同一请求从第三个候选获得回复；两个 deployment（一禁一健康）能降级；普通 400 不停用也不重试；禁用重试与全部候选被拒绝时正常终止。流式成功响应使用真实 Bedrock EventStream 编码，验证回复文本和 Messages 终止事件仅输出一次。单元测试另外覆盖识别边界（含流式 bytes body、prompt 回显、大小写键）、幂等告警、告警不含凭据以及飞书投递失败不影响请求。未进行真实 AWS 或线上验收

## v1.100.0 适配

上游 `_translate_reasoning_effort_to_anthropic` 新增必填 `max_tokens`。本分支传入映射后的 `maxTokens`，使 `max_completion_tokens` 优先级和 legacy thinking 预算上限保持一致

上游的 `reasoning_effort` 映射现在生成 `thinking.display: summarized`。本分支保留此行为，调用方显式指定的原生字段仍优先

Claude 的重新映射只作用于真实 Bedrock base model 解析为 `anthropic.*` 的部署，GPT-OSS 和 Nova 2 保留各自的 reasoning 参数

本分支复用上游 `normalize_bedrock_opus_output_config_effort`。例如 Claude Opus 4.6 的 `xhigh` 按上游规则归一为 `max`；对原生 `output_config` 的归一化在 provider-specific 参数合并后执行，并先复制字典以保护调用方对象

空回复诊断将已排队的 `tool_use` 起始块计为可见输出，因此零参数工具调用也能被正确识别。同步、异步和 thinking 转工具调用均有回归用例

## 模型配置

### OpenRouter Jev Decisions

Jev 使用 OpenRouter 的 [Decisions API](https://openrouter.ai/docs/api/api-reference/alphadecisions/submit-a-decisions-questions-and-answers-request)，输入 `state` 和 `questions`，返回 `answers`。网关提供 `POST /v1/decisions`、`POST /decisions` 和 `POST /alpha/decisions`，其中 `/alpha/decisions` 兼容 OpenRouter SDK 从 `/v1` 基址推导 Decisions 地址的方式

配置示例：

```yaml
model_list:
  - model_name: jev-latest
    litellm_params:
      model: openrouter/~typesafe/jev-latest
      api_key: os.environ/OPENROUTER_API_KEY
    model_info:
      mode: decisions
```

`~typesafe/jev-latest` 是 OpenRouter 的滚动别名。需要固定版本时，配置 `openrouter/typesafe/jev-1.13`。模型可以通过现有配置文件或模型管理接口添加；调用时使用对外的 `model_name`

在添加模型页面，Provider 选择 OpenRouter，Mode 选择 `Decisions - /decisions`。`Test Connect` 会发送一个原生判断请求来检查连接

```bash
curl http://localhost:4000/v1/decisions \
  -H "Authorization: Bearer $LITELLM_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "jev-latest",
    "state": {"ticket": "付款后页面一直空白"},
    "questions": {
      "is_bug": {
        "type": "noul",
        "instructions": "用户是否遇到了软件故障？"
      },
      "team": {
        "type": "choice",
        "instructions": "应该交给哪个团队处理？",
        "criteria": {"payments": "支付问题", "account": "账号问题"}
      },
      "urgency": {
        "type": "score",
        "instructions": "问题有多紧急？",
        "criteria": ["可以等待", "需要立即处理"]
      }
    }
  }'
```

响应保留 OpenRouter 的 `answers`、实际模型版本、概率、置信度及 `usage`。请求支持 `user`、`provider`、`session_id` 和 `trace`。网关使用现有虚拟 key 鉴权、模型访问限制、部署选路、重试和费用日志；每次实际调用都检查 deployment 属于 OpenRouter，没有可用 deployment 时按失败处理

上游地址默认为 `https://openrouter.ai/api/alpha/decisions`。部署的 `api_base` 或 `OPENROUTER_API_BASE` 以 `/v1` 结尾时，会替换为 `/alpha`；其他自定义基址后追加 `/decisions`。凭证优先使用 deployment 的 `api_key`，其次使用 `litellm.openrouter_key`、`OPENROUTER_API_KEY` 或 `OR_API_KEY`

费用优先使用 OpenRouter 返回的 `usage.cost`，缺失时按模型表的输入 token 单价计算；当前 Jev 输出 token 单价为零。`mode: decisions` 的健康检查发送一个最小判断请求。此适配覆盖 Decisions HTTP 接口和 `litellm.allm_passthrough_route`；调用方需要提交原生 Decisions 请求

### Bedrock application inference profile

每条 application inference profile deployment 都应声明与真实模型匹配的 Bedrock `base_model`，并将 `model_info` 放在 `litellm_params` 的同一层

遗漏 `base_model` 时，Converse 首次请求保留调用方的 adaptive 参数。如果上游以 HTTP 400 明确拒绝 adaptive，并且输出上限能容纳固定思考预算，网关会用同一部署重新签名并重试一次。预算低于 `max_tokens`，重试移除 `output_config.effort` 并保留其他输出配置。普通参数错误、权限拒绝和已经开始返回内容的流都不会触发这次重试。

```yaml
model_list:
  - model_name: claude-opus-5
    litellm_params:
      model: bedrock/arn:aws:bedrock:us-east-2:ACCOUNT:application-inference-profile/PROFILE
      aws_region_name: us-east-2
    model_info:
      base_model: us.anthropic.claude-opus-5
```

此类 ARN 会自动选择 Converse。`base_model` 用于模型能力识别和相关元信息，实际调用目标仍由 `litellm_params.model` 指定。`us.anthropic.claude-opus-5` 和 `global.anthropic.claude-opus-5` 都能识别 Opus 5 的 thinking 能力

Anthropic Messages 请求使用 `output_config.effort`；OpenAI Chat Completions 请求可使用 `reasoning_effort`。把 OpenAI 风格 `reasoning_effort=max` 直接交给 Messages 桥时，裸 ARN 在升级前后都会被上游归一为 `high`，此输入边界未在本次扩展处理

## 验证与发布边界

已对适配后的源码运行 Bedrock Chat 和 Anthropic Adapters 两个目录的测试：740 passed，0 failed。使用既有 Python 3.13 虚拟环境和固定的本地模型表，未重新构建 Rust 扩展或安装整套新 lockfile 环境

```bash
LITELLM_LOCAL_MODEL_COST_MAP=True python -m pytest \
  tests/unit/llms/bedrock/chat/ \
  tests/unit/llms/anthropic/messages/adapters/ \
  -q --tb=short
```

发布还需完整镜像构建、数据库迁移演练和真实 Bedrock 请求验收。v1.100.0 更新了 Docker 基础镜像并固定使用 Python 3.13；从原基线比较涉及 12 个数据库迁移文件，实际待执行项以部署数据库的迁移记录为准

本记录覆盖源码兼容验证，线上 `thinking.type.enabled` 报错仍需通过实际镜像版本与请求日志核对
