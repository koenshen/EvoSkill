# EvoSkill · SearchQA、TriviaQA 与 BIRD

使用 OpenCode 调用同一模型完成答题、提出修改和生成候选。按完整 dev 得分选出最佳版本，再评测 test。这里只运行原版。

## 1. 通用配置与特殊设置

在本机执行 `ssh cpu`，下列命令按顺序在同一个 Bash 终端中运行。使用 CPU 的 Conda base（Python 3.14.9）、OpenCode 和 Git 作者配置。只读取 `SkillOpt/data` 中已准备好的固定数据，各阶段均使用本仓库的实现。

| 任务参数 | Train / Dev / Test | Test 指标 |
|---|---|---|
| `searchqa` | 400 / 200 / 1,400 | EM、F1 |
| `triviaqa` | 1,600 / 200 / 1,000 | EM、F1 |
| `bird` | 834 / 200 / 500 | EX |

- 使用 `--harness openai-compatible`。保留原版最多 7 次迭代、保留 3 个前沿候选、连续 5 次无提升即停止的设置。`SKILLOPT_WORKERS` 控制 dev 与 test 答题并发。
- 每组在独立的 `workspace/` 中创建 Git 仓库，使用当前仓库配置的 Git 作者信息记录候选。Trace 放在 `workspace/` 外，避免进入候选提交。
- CPU 上使用 `$HOME/.opencode/bin/opencode`，下方 `PYTHONPATH` 指向该机现有的依赖缓存。更换机器或缓存失效时，请切换到已安装本仓库依赖的 Python 环境并移除该缓存路径。
- BIRD 的预测 SQL 和标准答案 SQL 每题共用 300 秒。函数只在 `bird` 任务中设置 `BIRD_SQL_TIMEOUT=300`。
- 每个模型和任务独立运行三次。`1`、`2`、`3` 是重复编号，仅用于区分结果目录和会话，训练参数保持原版。

## 2. 选择模型并输入密钥

`OPENAI_COMPATIBLE_MODEL` 可选 `deepseek-v4.1-flash-1017` 或 `z-ai/glm-5.3-flash`。两个角色的输出上限均为 131,072 tokens。

```bash
export OPENAI_COMPATIBLE_BASE_URL="https://apicz.boyuerichdata.com/v1"
export OPENAI_COMPATIBLE_MODEL="deepseek-v4.1-flash-1017"
export OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS=131072
export TARGET_OPENAI_COMPATIBLE_MAX_TOKENS=131072
export SKILLOPT_WORKERS=24
TRACE=1
```

输入聊天网关密钥，输入时不回显。

```bash
read -rsp 'LLM API key: ' OPENAI_COMPATIBLE_API_KEY; echo; export OPENAI_COMPATIBLE_API_KEY
```

Trace 可选，使用上述网关时建议开启。`TRACE=1` 让下方函数为每组单独设置 `LLM_TRACE_DIR`，设为 `TRACE=0` 可关闭。Trace 包括输入、回答和接口实际返回的推理内容与 token 用量，分享前请检查敏感信息。

### OpenCode 服务退出与日志

EvoSkill 在发起查询前检查当前工作目录的 OpenCode 子进程。子进程已经退出时，下一次查询或原有重试会启动新服务，沿用原模型、工具权限和网关配置。仍在运行的服务会继续复用。单次 HTTP 错误、限流或响应超时不会触发强制重启。技能文件变化时仍按原逻辑刷新服务。

每次 Agent 调用默认最多尝试 3 次，两次重试前分别等待 30 秒和 60 秒。恢复服务不会增加尝试次数，也不会单独重放请求。如果 EvoSkill 主进程已经退出，需要另行启动新的运行。

按下方命令启用 Trace 时，OpenCode 的标准错误会追加到 `$RESULT_DIR/traces/opencode.stderr.log`，同一运行内重启时保留之前的内容。未设置 `LLM_TRACE_DIR` 或无法打开日志时，标准错误随父进程输出，在下方 tmux 命令中进入 `run.log`。分享诊断日志前请检查其中的敏感信息。

## 3. 定义启动命令

在当前终端复制一次下方代码。它只定义 `run_evoskill`，第 4 步才会启动实验。[examples/searchqa/run.py](examples/searchqa/run.py) 先用 `--check-data` 核对固定数据和所需数据库。工作目录由程序新建。数据和代理配置详见[运行说明](examples/searchqa/README.md)。

<details>
<summary>展开并复制 run_evoskill 的 Bash 定义</summary>

```bash
run_evoskill() (
  BENCH=${1:-} REP=${2:-}
  [[ $# == 2 && $BENCH =~ ^(searchqa|triviaqa|bird)$ && $REP =~ ^[123]$ ]] ||
    { echo "用法：run_evoskill searchqa|triviaqa|bird 1|2|3"; exit 1; }
  : "${OPENAI_COMPATIBLE_API_KEY:?请先输入聊天网关密钥}"
  : "${OPENAI_COMPATIBLE_MODEL:?请先执行第 2 节的配置命令}"
  ROOT=/mnt/sdd3/xuancheng/code/github
  REPO="$ROOT/EvoSkill"
  SPLIT="$ROOT/SkillOpt/data/${BENCH}_split"
  PY="$HOME/miniconda3/bin/python"
  cd "$REPO" || exit 1
  [[ -x "$PY" ]] || { echo "找不到 $PY"; exit 1; }
  if [[ $BENCH == bird ]]; then
    export BIRD_DB_ROOT="$ROOT/bird-text-to-sql-260820/data_dev/dev_databases"
    export BIRD_SQL_TIMEOUT=300
  fi
  export PATH="$HOME/.opencode/bin:$PATH"
  export PYTHONPATH="$HOME/.cache/uv/archive-v0/Xgr_JH5lu1epaTUF"
  export OPENCODE_DISABLE_AUTOUPDATE=true
  command -v opencode >/dev/null || { echo "找不到 opencode"; exit 1; }
  GIT_AUTHOR_NAME=$(git config --get user.name) || { echo "缺少 Git user.name"; exit 1; }
  GIT_AUTHOR_EMAIL=$(git config --get user.email) || { echo "缺少 Git user.email"; exit 1; }
  export GIT_AUTHOR_NAME GIT_AUTHOR_EMAIL
  export GIT_COMMITTER_NAME="$GIT_AUTHOR_NAME" GIT_COMMITTER_EMAIL="$GIT_AUTHOR_EMAIL"
  base=("$PY" -Bu examples/searchqa/run.py --benchmark "$BENCH" --split-dir "$SPLIT")
  "${base[@]}" --check-data || exit 1

  MODEL_TAG="${OPENAI_COMPATIBLE_MODEL//\//-}"
  STAMP=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
  RUNS="/mnt/sdd3/xuancheng/${BENCH}-original-runs"
  NAME="evoskill_${BENCH}_${MODEL_TAG}_w${SKILLOPT_WORKERS}_rep$REP"
  if [[ $BENCH == bird ]]; then NAME="${NAME}_sql300"; fi
  NAME="${NAME}_${STAMP}_full"
  RESULT_DIR="$RUNS/$NAME"
  SESSION="evoskill-${BENCH}-${MODEL_TAG//./-}-${STAMP}-rep$REP"
  mkdir -p "$RUNS" && mkdir -m 700 "$RESULT_DIR" || exit 1
  git rev-parse HEAD > "$RESULT_DIR/commit.txt" || exit 1
  unset LLM_TRACE_DIR
  if [[ ${TRACE:-0} == 1 ]]; then export LLM_TRACE_DIR="$RESULT_DIR/traces"; fi

  cmd=("${base[@]}" --harness openai-compatible --model "$OPENAI_COMPATIBLE_MODEL"
    --workers "$SKILLOPT_WORKERS" --work-dir "$RESULT_DIR/workspace")
  tmux -L "$SESSION" new-session -d -s "$SESSION" -c "$REPO" bash -c '
    out=$1
    shift
    "$@" > "$out/run.log" 2>&1
    rc=$?
    echo "$rc" > "$out/exit.code"
    exit "$rc"
  ' _ "$RESULT_DIR" "${cmd[@]}" || exit 1
  printf '结果目录  %s\n日志  tail -f %s/run.log\n会话  tmux -L %s attach -t %s\n' \
    "$RESULT_DIR" "$RESULT_DIR" "$SESSION" "$SESSION"
)
```

</details>

## 4. 启动一组并核对结果

格式为 `run_evoskill 任务 重复编号`。下面一行只启动一个独立的 tmux 会话，训练结束后自动评测 test。

```bash
run_evoskill searchqa 1
```

例如，第 2 次运行 TriviaQA 用 `run_evoskill triviaqa 2`，第 3 次运行 BIRD 用 `run_evoskill bird 3`。

记下打印的结果目录。`commit.txt` 记录代码版本，`run.log` 记录进度。`exit.code` 为 `0` 时再核对测试题数和指标。启用 Trace 后，答题和优化调用分别保存在 `traces/target.jsonl` 和 `traces/optimizer.jsonl`。

| 相对结果目录的路径 | 内容 |
|---|---|
| `workspace/.evoskill/train_result.json` | 训练过程与最佳候选 |
| `workspace/.evoskill/test_summary.json` | 最佳候选、dev 分数和 `test` 指标 |
| `workspace/.evoskill/test_results.jsonl` | test 逐题结果 |

## 5. 从现有工作区恢复固定基准实验

`examples/searchqa/run.py` 支持以下两个独立参数。省略时仍从头运行，Agent 单次尝试默认 1200 秒。

- `--skill-proposer-timeout 3600` 只将技能提案的单次时限延长到 3600 秒。对应 OpenCode 本地消息的 HTTP 读取上限为 3660 秒。答题、生成技能、Dev、Test、单次上游模型调用的时限和重试次数均保持原值。
- `--resume-from` 指向已停止实验的 `workspace`。程序在全新的 `--work-dir` 中恢复采样位置、Git 候选分支及分数、反馈和 Dev 缓存，跳过初始 Dev。旧 OpenCode 会话、日志和未完成的提案均不会复制。

TriviaQA 每轮依次取两题。第 4 轮断点的采样偏移为 8，恢复后从第 5 轮的第 9、10 题开始，最多运行到第 7 轮，再对最佳候选执行完整 Test。旧版遇到全对的轮次可能没有保存进度，以断点文件为准。新版全对时也会保存。旧断点缺少连续未提升轮数时按 0 处理。

在 EvoSkill 仓库内设置 `OLD_RESULT_DIR` 为原实验的结果目录，`SPLIT` 为相同的 TriviaQA 划分目录。以下命令只检查数据、断点和候选，无需 API 密钥。

```bash
python -Bu examples/searchqa/run.py --benchmark triviaqa --split-dir "$SPLIT" \
  --resume-from "$OLD_RESULT_DIR/workspace" --check-data
```

正式恢复时，沿用原模型、网关、输出上限、并发和 Dev 策略，并使用新的结果目录和 Trace 目录。仅在本次续跑时，给第 3 节启动函数的 `cmd` 数组追加以下参数，放在 `tmux` 命令之前。

```bash
cmd+=(--resume-from "$OLD_RESULT_DIR/workspace" --skill-proposer-timeout 3600)
```

来源需保留实验工作区的 Git 历史、`frontier/*` 标签和 `.evoskill/loop_checkpoint.json`。如有晚于断点的未完成候选，程序会拒绝恢复。旧段只统计截至断点的有效用量，新段单独保存 Trace。
