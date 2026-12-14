"""LLM 客户端 - 封装 OpenAI 兼容 Chat Completions API，支持 Mock 与真实（API）模式。

真实模式不再依赖本地 Ollama 部署，改用远程 LLM API（OpenAI 兼容接口，
不绑定厂商），通过环境变量或构造参数配置：

LLM_BASE_URL   API 地址（含 /v1 前缀或网关根地址均可）：
                   例如 https://api.deepseek.com
                       或 https://api.deepseek.com/v1
                       https://qianfan.baidubce.com/v2
                       https://api.openai.com/v1
                       http://localhost:11434   （Ollama 的 /v1 兼容端点）
    LLM_API_KEY    访问密钥；无鉴权的网关心跳 Authorization 头
    LLM_MODEL      模型名：deepseek-chat / ernie-4.0-8k / gpt-4o-mini / qwen2.5:7b 等
    LLM_TIMEOUT    请求超时秒数（默认 120）

Mock 模式按 `task` 任务标识精确分发确定性响应，杜绝关键词误命中；
`task` 缺省时回退到关键词匹配，兼容遗留调用点。
"""
import hashlib
import json
import math
import os
from threading import local
import urllib.request
import urllib.error
import time
from typing import Optional

# 单次真实调用的输出 token 上限默认值。
# 注意：这是"每次调用"的上限，不是"整份代码"的上限——默认模型
# deepseek-chat 的最大输出就是 8192，盲目调大反而会被 API 拒绝。
# 要拿到更长代码，正确做法是分段续写（见 CodeExecutor._produce_code），
# 而不是把这个值调大；支持更长输出的模型可通过 LLM_MAX_TOKENS 放开。
DEFAULT_MAX_TOKENS = 8192

# 任务标识 -> Mock 响应（确定性、可复现，用于演示完整流水线）
_MOCK_TASKS = {
    "paper_reader": {
        "title": "AutoReproducer: 基于多智能体协作的论文自动复现与优化系统",
        "authors": ["AutoReproducer Team"],
        "method": "多智能体协作框架，包含 1 个 Orchestrator 与 7 个专职 Agent，"
                  "以状态机驱动论文复现与优化闭环",
        "dependencies": ["Python 3.11+", "PyTorch", "Streamlit", "PyPDF2"],
        "metrics": {"accuracy": 0.85, "f1_score": 0.82},
        "metric_units": {"accuracy": "fraction", "f1_score": "fraction"},
        "dataset": "CIFAR-10",
        "code_url": "https://github.com/example/autoreproducer",
    },
    "resource_finder": {
        "code_repo_url": "https://github.com/example/repo",
        "alternative_repos": ["https://github.com/example/repo-alt"],
        "dataset_url": "https://example.com/dataset",
        "confidence": 0.7,
    },
    "env_builder": {
        "required_packages": ["torch>=2.0.0", "torchvision>=0.15.0",
                              "numpy>=1.24.0", "tqdm>=4.65.0"],
        "python_version": "3.11",
        "dockerfile": (
            "FROM python:3.11-slim\n"
            "WORKDIR /app\n"
            "COPY requirements.txt .\n"
            "RUN pip install -r requirements.txt"
        ),
        "setup_commands": ["pip install -r requirements.txt"],
    },
# 纯标准库实现：不依赖 numpy 等第三方包，确保无额外依赖环境下
    # Mock 端到端链路可真实执行（CodeExecutor 会以子进程运行本代码）。
    "code_executor": (
        "import json\n"
        "print('Training complete. Test accuracy: 85.2%')\n"
        "print('Final f1_score: 0.8234')\n"
        "print('Final loss: 0.3120')\n"
        "print('AUTOREPRO_METRICS: ' + json.dumps({'version': 1, 'metrics': ["
        "{'name': 'accuracy', 'value': 0.852, 'unit': 'fraction', 'split': 'test', 'stage': 'final'}, "
        "{'name': 'f1_score', 'value': 0.8234, 'unit': 'fraction', 'split': 'test', 'stage': 'final'}, "
        "{'name': 'loss', 'value': 0.3120, 'unit': '', 'split': 'test', 'stage': 'final'}"
        "]}, allow_nan=False))\n"
    ),
    "result_validator": {
        "match": True,
        "differences": [],
        "confidence": 0.85,
        "analysis": "运行结果与论文声明基本一致(复现成功):准确率差异小于 0.5% 阈值",
    },
    "verifier": {"pass": True, "issues": [],
                 "fix_suggestions": [], "confidence": 0.9},
"optimizer_arms": {
        "suggestions": [
            "将学习率从 0.01 降至 0.005 并配合余弦退火",
            "将 SGD 替换为 AdamW 并加入权重衰减 1e-4",
            "增加 Batch Normalization 层以稳定训练",
        ]
    },
    # Mock 补丁：可真实执行的改进版脚本（epochs 提升,accuracy 85.2% -> 90.0%,
    # 相对提升约 5.6% >= 3%,用于演示"真实执行 + Keep/Reject"闭环）
    "optimizer_patch": (
        "def train(epochs=20):\n"
        "    correct = 0\n"
        "    total = 200\n"
        "    for e in range(epochs):\n"
        "        correct = int(total * 0.90)\n"
        "    print('Training complete. Test accuracy: 90.0%')\n"
        "    print('Final loss: 0.1800')\n"
        "    return correct / total\n"
        "\n"
        "if __name__ == '__main__':\n"
        "    train()\n"
    ),
}


def _env_or(key: str, default: str = "") -> str:
    return os.environ.get(key, default).strip()


def _env_int(key: str, default: int) -> int:
    raw = _env_or(key, "")
    try:
        return int(raw) if raw else default
    except ValueError:
        return default


class LLMClient:
    """OpenAI 兼容 LLM API 客户端，支持 Mock 模式（默认演示）与真实(API)模式。

    真实模式向 ``{base_url}/chat/completions`` 发送 OpenAI 格式请求
    （body: model/messages/temperature/stream；Auth: Bearer key），按
    ``choices[0].message.content`` 解析返回值。base_url 已含 /v1、/v2 等
    版本前缀时自动兼容，不做重复拼接；未配置 base_url/model 时返回
    明确的配置错误提示，便于快速定位。
    """

    def __init__(self, base_url: str = "", model: str = "",
                 api_key: str = "", timeout: Optional[int] = None,
                 mock_mode: bool = False,
                 usage_hook=None,
                 max_tokens: Optional[int] = None):
        self.base_url = (base_url or _env_or("LLM_BASE_URL")).rstrip("/")
        self.model = model or _env_or("LLM_MODEL")
        self.api_key = api_key or _env_or("LLM_API_KEY")
        self.timeout = timeout or _env_int("LLM_TIMEOUT", 120)
        # 单次调用输出上限：构造参数 > LLM_MAX_TOKENS > DEFAULT_MAX_TOKENS
        self.max_tokens = (int(max_tokens) if max_tokens
                           else _env_int("LLM_MAX_TOKENS", DEFAULT_MAX_TOKENS))
        self.mock_mode = mock_mode
        self.call_count = 0
        # 用量计量钩子（可选）：真实调用成功且响应含 usage 时回调
        # usage_hook(model=..., prompt_tokens=..., completion_tokens=...,
        #            duration_seconds=...)，由上层（AuditLogger）按 plan 归账。
        self.usage_hook = usage_hook
        # 真实调用累计用量（plan 级计量源）：token 与 LLM 侧耗时
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_llm_seconds = 0.0
        # 最近一次真实调用的 usage（{"prompt_tokens","completion_tokens",
        # "total_tokens"}）
        self.last_usage: dict = {}
        # 最近一次真实调用的 finish_reason（"stop"/"length"/...）。
        # 供上层诊断"输出被截断"——"length"表示撞到 max_tokens。
        self.last_finish_reason = ""
        self._planner_retry = local()

    def chat(self, prompt: str, system_prompt: str = "",
             temperature: float = 0.3, task: str = "") -> str:
        """发送聊天请求到 LLM API。

        Args:
            prompt: 用户提示词。
            system_prompt: 系统提示词（真实模式生效）。
            temperature: 采样温度。
            task: 任务标识。Mock 模式按此分发，真实规划重试也据此匹配前一次调用。
        """
        self.call_count += 1
        if self.mock_mode:
            return self._mock_response(prompt, task)
        return self._real_chat(prompt, system_prompt, temperature, task)

    # ---------------- 真实模式（远程 API） ----------------

    def _endpoint(self) -> str:
        """OpenAI 兼容 Chat Completions 端点（兼容 /v1、/v2 前缀，不重复拼接）。"""
        base = self.base_url.rstrip("/")
        if base.endswith("/v1") or base.endswith("/v2"):
            return f"{base}/chat/completions"
        return f"{base}/v1/chat/completions"

    def has_reasoning_cutoff_retry(self, task: str) -> bool:
        """Whether this thread confirmed a recoverable provider cutoff for this task."""
        return getattr(self._planner_retry, "identity", None) == (self.base_url, self.model, task)

    def continue_protocol_correction(self) -> bool:
        """Keep a proven cutoff workaround within this protocol's existing correction budget."""
        return self._continue_correction('experiment_protocol', self.last_protocol_transport)

    def continue_comparison_correction(self) -> bool:
        """Carry a proven transport fix through the final citation correction."""
        return self._continue_correction('author_claim_comparison', self.last_comparison_transport)

    def _continue_correction(self, task, transport):
        identity = (self.base_url, self.model, task)
        if (getattr(self._planner_retry, 'completed_correction', None) != identity
                or transport.get('finish_reason') != 'stop'):
            return False
        self._planner_retry.identity = identity
        return True

    def clear_protocol_correction(self):
        for field in ('identity', 'completed_correction'):
            if getattr(self._planner_retry, field, None) == (self.base_url, self.model, 'experiment_protocol'):
                setattr(self._planner_retry, field, None)

    @property
    def last_comparison_transport(self):
        """Measured provider metadata for this thread's latest comparison request."""
        return dict(getattr(self._planner_retry, "comparison_transport", {}))

    @property
    def last_protocol_transport(self):
        """Provider metadata for this thread's latest experiment-protocol call."""
        return dict(getattr(self._planner_retry, "protocol_transport", {}))

    @property
    def last_paper_batch_transport(self):
        return dict(getattr(self._planner_retry, "paper_batch_transport", {}))

    def enable_partial_comparison_retry(self, error: json.JSONDecodeError) -> bool:
        return self.enable_partial_json_retry("author_claim_comparison", error)

    def enable_partial_json_retry(self, task: str, error: json.JSONDecodeError) -> bool:
        """Apply this request's measured cutoff to the caller's existing JSON correction."""
        identity = (self.base_url, self.model, task)
        pending = getattr(self._planner_retry, "partial_json", None)
        if pending is None or not isinstance(error, json.JSONDecodeError):
            return False
        self._planner_retry.partial_json = None
        if pending != (identity, hashlib.sha256(error.doc.encode("utf-8", errors="surrogatepass")).digest()):
            return False
        # The standard decoder points at the opening quote of an unterminated
        # string. For missing delimiters/values it points at the missing token.
        if not (error.msg == "Unterminated string starting at" or
                (error.pos == len(error.doc) and error.msg in {
                    "Expecting value", "Expecting ',' delimiter", "Expecting ':' delimiter",
                    "Expecting property name enclosed in double quotes"})):
            return False
        self._planner_retry.identity = identity
        return True

    def _real_chat(self, prompt: str, system_prompt: str,
                   temperature: float, task: str = "") -> str:
        """真实 API 调用（OpenAI Chat Completions 格式，非流式）。"""
        transport = {}
        self._planner_retry.protocol_transport = transport if task == "experiment_protocol" else {}
        self._planner_retry.completed_correction = None
        self._planner_retry.paper_batch_transport = transport if task == "paper_reader_batch" else {}
        self._planner_retry.comparison_transport = {}
        self._planner_retry.partial_json = None
        if not self.base_url:
            return ("[LLM API Error: 未配置 base_url——请传入 base_url 参数或"
                    "设置环境变量 LLM_BASE_URL]")
        if not self.model:
            return ("[LLM API Error: 未配置 model——请传入 model 参数或"
                    "设置环境变量 LLM_MODEL]")

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "stream": False,
            # 单次调用上限（默认 8192，见 DEFAULT_MAX_TOKENS 注释：
            # 这是"每次"上限，超长代码靠续写拼接而非调大此值）
            "max_tokens": self.max_tokens,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        # Let the planner own the retry and its request budget. A reasoning-only
        # cutoff can otherwise use the entire output allowance on both attempts.
        retry_identity = (self.base_url, self.model, task)
        if self.has_reasoning_cutoff_retry(task):
            payload["thinking"] = {"type": "disabled"}
            if task in {'experiment_protocol', 'author_claim_comparison'}:
                self._planner_retry.completed_correction = retry_identity
        if task in {"experiment_protocol", "paper_reader_batch"}:
            transport.update(output_token_limit=payload["max_tokens"],
                             thinking_disabled=payload.get("thinking") == {"type": "disabled"})
        self._planner_retry.identity = None
        try:
            req = urllib.request.Request(self._endpoint(),
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"), headers=headers)
            t0 = time.monotonic()
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                result = json.loads(resp.read().decode("utf-8"))
            choice = result["choices"][0]
            message = choice["message"]
            finish_reason = str(choice.get("finish_reason") or "")
            self.last_finish_reason = finish_reason
            self._record_usage(result, time.monotonic() - t0)
            content = message["content"] or ""
            official_cutoff = ("thinking" not in payload and finish_reason == "length"
                               and self.base_url.lower() in {"https://api.deepseek.com", "https://api.deepseek.com/v1"}
                               and self.model in {"deepseek-flash", "deepseek-v4-flash", "deepseek-v4-pro"})
            if task in {"author_claim_comparison", "experiment_protocol", "paper_reader_batch"}:
                usage = result.get("usage")
                usage = usage if isinstance(usage, dict) else {}
                details = usage.get("completion_tokens_details")
                reasoning = details.get("reasoning_tokens") if isinstance(details, dict) else None
                completion = usage.get("completion_tokens")
                measured = {name: usage[name] for name in ("prompt_tokens", "completion_tokens", "total_tokens")
                            if type(usage.get(name)) is int and usage[name] >= 0}
                if type(reasoning) is int and reasoning >= 0:
                    measured["reasoning_tokens"] = reasoning
                measured["finish_reason"] = finish_reason if finish_reason in {
                    "stop", "length", "tool_calls", "content_filter", "function_call"} else "unknown"
                if task != "author_claim_comparison":
                    transport.update(measured)
                    if isinstance(message.get("content"), str):
                        transport["visible_content_chars"] = len(message["content"])
                else:
                    self._planner_retry.comparison_transport = measured
                if (task in {"author_claim_comparison", "experiment_protocol"} and official_cutoff
                        and isinstance(content, str) and content.lstrip().startswith("{")
                        and type(reasoning) is int and type(completion) is int
                        and 0 < reasoning < completion <= self.max_tokens and 2 * reasoning > completion):
                    self._planner_retry.partial_json = (
                        retry_identity, hashlib.sha256(content.strip().encode("utf-8", errors="surrogatepass")).digest())
            if (official_cutoff and not content.strip() and message.get("reasoning_content")
                    and task in {"experiment_protocol", "discovered_repository_plan",
                                 "discovered_repository_plan_review", "author_execution_plan", "repository_identity_review",
                                 "author_claim_comparison", "paper_reader_batch"}):
                self._planner_retry.identity = retry_identity
            return content
        except (KeyError, IndexError, TypeError):
            return "[LLM API Error: 响应缺少 choices[0].message.content]"
        except urllib.error.HTTPError as e:
            if task in {"experiment_protocol", "paper_reader_batch"}:
                transport["http_status"] = e.code
            body = ""
            try:
                body = e.read().decode("utf-8")[:300]
            except Exception:
                pass
            return f"[LLM API Error: HTTP {e.code} {body}]"
        except Exception as e:
            return f"[LLM API Error: {e}]"

    def _record_usage(self, result: dict, elapsed: float) -> None:
        """按 OpenAI 兼容响应的 usage 字段累计用量并触发计量 hook。

        响应 usage 缺失（部分网关不返回）时视为 0 token，不误伤累计；
        usage_hook 供 AuditLogger 按当前 plan 归账（LLM token + 耗时）。
        """
        p, c, t = self.extract_token_usage(result)
        self.last_usage = {
            "prompt_tokens": p,
            "completion_tokens": c,
            "total_tokens": t,
        }
        usage = result.get('usage') if isinstance(result, dict) else None
        if isinstance(usage, dict):
            cost = usage.get('monetary_cost', usage.get('cost'))
            if type(cost) in (int, float) and math.isfinite(cost) and cost >= 0:
                self.last_usage['monetary_cost'] = cost
        if p or c:
            self.total_prompt_tokens += p
            self.total_completion_tokens += c
            self.total_llm_seconds += elapsed
            if self.usage_hook:
                try:
                    self.usage_hook(
                        model=self.model,
                        prompt_tokens=p,
                        completion_tokens=c,
                        duration_seconds=elapsed)
                except Exception:
                    # 计量钩子失败不影响正常调用返回
                    pass

    def is_truncated(self) -> bool:
        """最近一次真实调用是否因撞到 max_tokens 而截断。

        `finish_reason == "length"` 是 API 侧给出的**确定性**截断信号——
        比"末尾字符看起来像断句"这类启发式判据可靠得多。上层据此决定
        是否触发续写（见 CodeExecutor._produce_code）。
        """
        return self.last_finish_reason == "length"

    @staticmethod
    def extract_token_usage(result: Optional[dict]) -> tuple:
        """从 OpenAI 兼容响应提取 (prompt_tokens, completion_tokens, total_tokens)。

        兼容两种常见的 usage 形态：
        - {"usage": {"prompt_tokens": n, "completion_tokens": n, "total_tokens": n}}
        - {"usage": {"input_tokens": n, "output_tokens": n}}（部分网关别名）
        total_tokens 缺失时按 prompt + completion 推算；均缺失返回 (0, 0, 0)。
        """
        usage = (result or {}).get("usage") or {}
        if not isinstance(usage, dict):
            return 0, 0, 0
        prompt = usage.get("prompt_tokens",
                           usage.get("input_tokens", 0)) or 0
        completion = usage.get("completion_tokens",
                               usage.get("output_tokens", 0)) or 0
        total = usage.get("total_tokens", 0) or 0
        try:
            prompt = int(prompt)
            completion = int(completion)
            total = int(total)
        except (TypeError, ValueError):
            return 0, 0, 0
        if not total:
            total = prompt + completion
        return prompt, completion, total

    # ---------------- Mock 模式 ----------------

    def _mock_response(self, prompt: str, task: str = "") -> str:
        """Mock 响应：优先按 task 精确分发；缺失时回退到关键词匹配。"""
        if task and task in _MOCK_TASKS:
            value = _MOCK_TASKS[task]
            return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)

        # ------- 回退：关键词匹配（兼容未传 task 的调用点）-------
        if "质量验证器" in prompt or "待验证输出" in prompt:
            return json.dumps(_MOCK_TASKS["verifier"], ensure_ascii=False)
        if "比对论文声明" in prompt or "提取到的实际指标" in prompt:
            return json.dumps(_MOCK_TASKS["result_validator"], ensure_ascii=False)
        if "代码仓库" in prompt and "推测" in prompt:
            return json.dumps(_MOCK_TASKS["resource_finder"], ensure_ascii=False)
        if "运行环境配置" in prompt or "Dockerfile" in prompt:
            return json.dumps(_MOCK_TASKS["env_builder"], ensure_ascii=False)
        if "训练代码" in prompt or "生成Python代码" in prompt:
            return _MOCK_TASKS["code_executor"]
        if "优化建议" in prompt or "optimize" in prompt.lower():
            return json.dumps(_MOCK_TASKS["optimizer_arms"], ensure_ascii=False)
        if "提取结构化信息" in prompt or "论文内容" in prompt:
            return json.dumps(_MOCK_TASKS["paper_reader"], ensure_ascii=False)
        return f"[Mock Response] 收到请求: {prompt[:50]}..."

    def get_call_count(self) -> int:
        return self.call_count

    def reset_call_count(self) -> None:
        """重置调用计数（用于预算统计口径归零）。"""
        self.call_count = 0
