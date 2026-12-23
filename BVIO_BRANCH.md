# litellm-Bvio 分支维护说明

## 当前基线

`litellm-Bvio` 从 `v1.104.2`（分支提交 `f079c6a8`）升级到官方 [v1.104.3](https://docs.litellm.ai/release_notes/v1.104.3/v1-104-3)，对应 [3645fe0a](https://github.com/BerriAI/litellm/commit/3645fe0a1cada9e3b4f0cbd50d5e1d436d5b21cb)。[早期升级记录](BVIO_UPGRADE_AUDIT.md) 仅供追溯

原厂 TypeSafe Jev、统一 Decisions API、Jev 健康检查请求和 Anthropic 拒答映射直接使用上游实现。Bvio 继续兼容旧版 OpenRouter 请求，以及网关排序、路由、告警和特定供应商的参数要求

镜像构建使用完整 checkout 的仓库根 `Dockerfile`，构建上下文需要包含 UI 和 Rust。UI 安装不挂载 npm cache，uv 禁止托管 Python 下载并显式使用 `/usr/bin/python3.13`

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

## Bvio 兼容行为

| 功能 | 本分支处理 |
| --- | --- |
| 模型列表 | `/models` 和 `/v1/models` 按 `model_info.sort_order` 升序排列。同组取最小有效数值，缺失或无效的排最后，同值按对外模型 ID 排序 |
| AtlasCloud Responses | 仅对 `api.atlascloud.ai` 移除输入内容块中的 `prompt_cache_breakpoint`，不改动调用方对象 |
| OpenRouter Jev | 保留旧请求的 `provider`、`user`、`session_id` 和 `trace`，兼容 `mode: decisions` 和 `/alpha/decisions` |
| 空回复诊断 | 完成流没有可见文本或工具调用时记录一次 warning，包含模型、结束原因、输出 token 数 |
| ARN 下的 adaptive thinking | application inference profile 不因无法解析模型能力而被降级为固定 thinking 预算 |
| 旧 thinking 参数 | 通过 `model_info.base_model` 识别真实模型；需要 adaptive 的模型执行转换，Claude 4.6 保留上游接受的显式 legacy 预算 |
| 高 effort 与关闭 thinking 的冲突 | `xhigh` / `max` 所需的 thinking 缺失或关闭时启用 adaptive；`high` 及以下尊重显式 disabled |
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
2. proxy 环境下同时把 `LiteLLM_ProxyModelTable.blocked` 写为 true。`ModelRepository.table` 已被 config-sync 包装，该写入自带跨副本广播；reconcile 从 DB 行读回 `blocked`，因此重启和其他 pod 都生效，不需要额外的内存黑名单。config.yaml 的部署在 DB 里没有行，只有本进程内存生效，reload 会恢复
3. 通过 `FEISHU_WEBHOOK_URL` 发送告警，内容包含 deployment id、model（ARN 原文，用于定位 AWS 账号和 inference profile）、model group 和上游错误原文。只放已解析出的上游 message，不放 `str(exception)`：后者带请求上下文，可能含签名 URL 里的凭据。未配置该变量时只跳过告警，投递失败也不影响请求

按 deployment 处理，不做账号级连带：同一 AWS 账号下的其他模型各自被请求到时各自命中、各自停用、各自告警。按 ARN 账号号分组只对 ARN 形态有效，省下的也只是每个模型一次失败请求

停用发生在失败回调里，fallback 路径另有一处钩子（该路径的 deployment 因 `has_logged_async_failure` 不走失败回调）。停用不改变候选列表长度，`should_retry_this_error` 统计的 `all_deployments` 保持不变，因此同一请求仍按原有 `num_retries` / retry policy 重试健康候选，两个 deployment 的模型组也能正常降级；`num_retries: 0` 时保留原错误

停用不是 cooldown，`disable_cooldowns` 与 deployment 的 `cooldown_time: 0` 不再能停用它；这两个开关只影响 cooldown 路径

本地 HTTP 服务回归覆盖 Chat Completions 和 Anthropic Messages 的流式及非流式入口：连续命中后同一请求从第三个候选获得回复；两个 deployment（一禁一健康）能降级；普通 400 不停用也不重试；禁用重试与全部候选被拒绝时正常终止。流式成功响应使用真实 Bedrock EventStream 编码，验证回复文本和 Messages 终止事件仅输出一次。单元测试另外覆盖识别边界（含流式 bytes body、prompt 回显、大小写键）、幂等告警、告警不含凭据以及飞书投递失败不影响请求。未进行真实 AWS 或线上验收

## 数据库兼容性

从 `v1.104.2` 升到 `v1.104.3` 没有新增数据库迁移，Prisma schema 保持不变

从 `v1.100.0` 到 `v1.104.2` 新增 28 项迁移。实际待执行项取决于目标数据库的迁移记录。上线前先备份，在生产副本演练升级和回滚

- [影子评估迁移](litellm-proxy-extras/litellm_proxy_extras/migrations/20260831000000_shadow_eval_typed_targets/migration.sql) 将 `LiteLLM_ShadowEvalJob.api_key_id` 改名为 `target_id`，旧记录的 `target_type` 默认为 `key`。旧版查询依赖原字段。使用此功能时应避免新旧实例混跑，回滚镜像前还需恢复旧版兼容的表结构和数据
- [JWT 映射迁移](litellm-proxy-extras/litellm_proxy_extras/migrations/20260717000000_cascade_delete_jwt_key_mapping_on_token_delete/migration.sql) 为 token 外键启用级联删除，删除 token 时会一起删除对应映射
- `LiteLLM_SpendLogs` 新增 `litellm_call_id`。两个索引迁移文件仅执行 `SELECT 1`，需要按实际查询和分区方式核查 `api_key, startTime` 与 `litellm_call_id` 索引是否存在

## 模型配置

### 原厂 TypeSafe Jev

在 Add Model 的 Provider 下拉框选择 `TypeSafe`，填入 `typesafe/jev-latest` 和 TypeSafe API Key。使用默认服务地址时可以留空 API Base。Mode 留空时，Test Connect 会按模型元数据使用 `evaluation`，向 `/v1/systemone` 发送测试请求

调用原厂模型时请省略 `safety_identifier`。从本版开始，向不支持该字段的供应商传入它会返回 400。需要兼容旧客户端时，可以为对应 deployment 设置 `drop_params: true`

原厂和 OpenRouter 使用不同的模型别名，避免路由在两个供应商之间混选

```yaml
model_list:
  - model_name: jev-native
    litellm_params:
      model: typesafe/jev-latest
      api_key: os.environ/TYPESAFE_API_KEY
    model_info:
      mode: evaluation
```

原厂格式使用 `POST /v1/systemone`。以下请求体可直接发给网关

```json
{
  "model": "jev-native",
  "state": "The checkout page returns a 500 error.",
  "questions": {
    "is_bug": {"type": "noul", "instructions": "Does this report describe a bug?"}
  }
}
```

统一格式使用 `POST /v1/decisions` 或 `POST /decisions`，传入 `input` 和问题数组。两个地址收到带 `state` 且不带 `input` 的请求时，会走旧版 OpenRouter 路径。原厂格式请使用 `/v1/systemone`

### OpenRouter Jev Decisions

Jev 使用 OpenRouter 的 [Decisions API](https://openrouter.ai/docs/api/api-reference/alphadecisions/submit-a-decisions-questions-and-answers-request)，输入 `state` 和 `questions`，返回 `answers`。网关提供 `POST /v1/decisions`、`POST /decisions` 和 `POST /alpha/decisions`，其中 `/alpha/decisions` 兼容 OpenRouter SDK 从 `/v1` 基址推导 Decisions 地址的方式

以下配置保留旧客户端使用的模型别名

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

使用隔离的 Python 3.12 环境、对应版本的官方 Rust 扩展和本地模型价格表验证。回归范围包括 Jev 两种协议、鉴权与选路、模型列表、Bedrock 和 Anthropic 适配器、AtlasCloud Responses、告警及前端添加模型表单。另启动本地 LiteLLM 代理，使用模拟上游核对实际 HTTP 请求路径和模型顺序

在临时 PostgreSQL 16 中先执行 161 项旧版 SQL 迁移，写入一条影子评估记录，再执行 28 项新增迁移。原目标 ID 和默认目标类型均符合预期。另用临时库执行了 `prisma migrate deploy`，从 161 项升级到 189 项，重复执行无待迁移项。此演练未覆盖生产数据量、并发写入、真实供应商计费或容器内的启动迁移流程
