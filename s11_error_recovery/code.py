#!/usr/bin/env python3
"""
s11: Error Recovery — retry / escalate / fallback / reactive compact.
Run:  python s11_error_recovery/code.py
Need: pip install zai-sdk python-dotenv (local Ollama via OpenAI-compatible endpoint)
Changes from s10:
    - with_retry: exponential backoff for 429 / 529 (overloaded)
    - 529 x N -> switch to FALLBACK_MODEL
    - finish_reason == "length" -> escalate max_tokens, then continuation prompts
    - is_prompt_too_long_error -> reactive_compact (once), then give up
    - OpenAI style: finish_reason, msg.model_dump, role:"tool" messages
"""
import os, subprocess, json, random, time
from pathlib import Path

try:
    import readline
    readline.parse_and_bind('set bind-tty-special-chars off')
except ImportError:
    pass

from zai import ZhipuAiClient
from dotenv import load_dotenv

load_dotenv(override=True)
if os.getenv("ANTHROPIC_BASE_URL"):
    os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)
    
WORKDIR = Path.cwd()
SKILLS_DIR = WORKDIR / "skills"
TRANSCRIPT_DIR = WORKDIR / ".transcripts"
TOOL_RESULTS_DIR = WORKDIR / ".task_outputs" / "tool-results"
# ollama
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")
client = ZhipuAiClient(api_key="ollama", base_url=OLLAMA_BASE_URL, max_retries=0)
MODEL = os.environ.get("OLLAMA_MODEL", "gemma4:e4b")
MEMORY_DIR = WORKDIR / ".memory"; MEMORY_DIR.mkdir(exist_ok=True)
MEMORY_INDEX = MEMORY_DIR / "MEMORY.md"

# ── Recovery Config ──
PRIMARY_MODEL = MODEL
FALLBACK_MODEL = os.environ.get("OLLAMA_FALLBACK_MODEL", "")  # 空 = 无备选
BASE_DELAY_MS = 1000
MAX_RETRIES = 3
MAX_CONSECUTIVE_529 = 2
DEFAULT_MAX_TOKENS = 2048
ESCALATED_MAX_TOKENS = 4096
MAX_RECOVERY_RETRIES = 2
CONTINUATION_PROMPT = ("Your previous reply was cut off by max_tokens. "
                       "Continue exactly where you stopped, without repeating "
                       "earlier content.")

# ── Prompt Sections ──
PROMPT_SECTIONS = {
    "identity": "You are a coding agent. Act, don't explain.",
    "tools": "Available tools: bash, read_file, write_file.",
    "workspace": f"Working directory: {WORKDIR}",
    "memory": "Relevant memories are injected below when available.",
}
def assemble_system_prompt(context: dict) -> str:
    """Select and join prompt sections based on current context."""
    sections = []
    # Always loaded — identity, tools, workspace
    sections.append(PROMPT_SECTIONS["identity"])
    sections.append(PROMPT_SECTIONS["tools"])
    sections.append(PROMPT_SECTIONS["workspace"])
    # Conditional — memory loaded when MEMORY.md exists and has content
    memories = context.get("memories", "")
    if memories:
        sections.append(f"Relevant memories:\n{memories}")
    return "\n\n".join(sections)
_last_context_key = None
_last_prompt = None
def get_system_prompt(context: dict) -> str:
    """Cache wrapper — reassemble only when context changes.
    Uses json.dumps for deterministic serialization, not Python's hash()
    which has process randomization and fails on nested dicts/lists.
    This cache only avoids redundant string assembly within a process.
    Real Claude Code additionally protects API-level prompt cache via
    stable section ordering and SYSTEM_PROMPT_DYNAMIC_BOUNDARY.
    """
    global _last_context_key, _last_prompt
    key = json.dumps(context, sort_keys=True, ensure_ascii=False, default=str)
    if key == _last_context_key and _last_prompt:
        print("  \033[90m[cache hit] system prompt unchanged\033[0m")
        return _last_prompt
    _last_context_key = key
    _last_prompt = assemble_system_prompt(context)
    loaded = ["identity", "tools", "workspace"]
    if context.get("memories"):
        loaded.append("memory")
    print(f"  \033[32m[assembled] sections: {', '.join(loaded)}\033[0m")
    return _last_prompt
# ── Tools ──
def safe_path(p: str) -> Path:
    path = (WORKDIR / p).resolve()
    if not path.is_relative_to(WORKDIR):
        raise ValueError(f"Path escapes workspace: {p}")
    return path
def run_bash(command: str) -> str:
    try:
        r = subprocess.run(command, shell=True, cwd=WORKDIR,
                            capture_output=True, text=True, timeout=120)
        out = (r.stdout + r.stderr).strip()
        return out[:50000] if out else "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: Timeout (120s)"
def run_read(path: str, limit: int | None = None) -> str:
    try:
        lines = safe_path(path).read_text().splitlines()
        if limit and limit < len(lines):
            lines = lines[:limit] + [f"... ({len(lines) - limit} more lines)"]
        return "\n".join(lines)
    except Exception as e:
        return f"Error: {e}"
def run_write(path: str, content: str) -> str:
    try:
        file_path = safe_path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content)
        return f"Wrote {len(content)} bytes to {path}"
    except Exception as e:
        return f"Error: {e}"
TOOLS = [
    {"type": "function", "function": {"name": "bash", "description": "Run a shell command.",
        "parameters": {"type": "object",
                        "properties": {"command": {"type": "string"}},
                        "required": ["command"]}}},
    {"type": "function", "function": {"name": "read_file", "description": "Read file contents.",
        "parameters": {"type": "object",
                        "properties": {"path": {"type": "string"},
                                        "limit": {"type": "integer"}},
                        "required": ["path"]}}},
    {"type": "function", "function": {"name": "write_file", "description": "Write content to a file.",
        "parameters": {"type": "object",
                        "properties": {"path": {"type": "string"},
                                        "content": {"type": "string"}},
                        "required": ["path", "content"]}}},
]
TOOL_HANDLERS = {"bash": run_bash, "read_file": run_read, "write_file": run_write}
# ── Context ──
def update_context(context: dict, messages: list) -> dict:
    """Derive context from real state: which tools exist, whether memory files exist."""
    memories = ""
    if MEMORY_INDEX.exists():
        content = MEMORY_INDEX.read_text().strip()
        if content:
            memories = content
    return {
        "enabled_tools": list(TOOL_HANDLERS.keys()),
        "workspace": str(WORKDIR),
        "memories": memories,
    }
    

class RecoveryState:
    """Track recovery attempts across the loop."""
    def __init__(self):
        self.has_escalated = False
        self.recovery_count = 0
        self.consecutive_529 = 0
        self.has_attempted_reactive_compact = False
        self.current_model = PRIMARY_MODEL

def retry_delay(attempt, retry_after=None):
    """Exponential backoff with jitter. Retry-After takes priority."""
    if retry_after:
        return retry_after
    base = min(BASE_DELAY_MS * (2 ** attempt), 32000) / 1000
    jitter = random.uniform(0, base * 0.25)
    return base + jitter

def with_retry(fn, state: RecoveryState):
    """Exponential backoff for transient errors (429/529).
    Non-transient errors are re-raised for the outer handler."""
    for attempt in range(MAX_RETRIES):
        try:
            result = fn()
            state.consecutive_529 = 0
            return result
        except Exception as e:
            name = type(e).__name__
            msg = str(e).lower()
            # zai SDK 的异常带 status_code 属性，比字符串匹配可靠
            status = getattr(e, "status_code", None)
            # 429 rate limit -> exponential backoff
            if "ratelimit" in name.lower() or status == 429 or "429" in msg:
                delay = retry_delay(attempt)
                print(f"  \033[33m[429 rate limit] retry {attempt+1}/{MAX_RETRIES},"
                        f" wait {delay:.1f}s\033[0m")
                time.sleep(delay)
                continue
            # 529 overloaded -> exponential backoff + fallback model
            if "overloaded" in name.lower() or status == 529 or "529" in msg or "overloaded" in msg:
                state.consecutive_529 += 1
                if state.consecutive_529 >= MAX_CONSECUTIVE_529:
                    if FALLBACK_MODEL:
                        state.current_model = FALLBACK_MODEL
                        state.consecutive_529 = 0
                        print(f"  \033[31m[529 x{MAX_CONSECUTIVE_529}]"
                                f" switching to {FALLBACK_MODEL}\033[0m")
                    else:
                        state.consecutive_529 = 0
                        print(f"  \033[31m[529 x{MAX_CONSECUTIVE_529}]"
                                f" no FALLBACK_MODEL_ID configured, continuing retry\033[0m")
                delay = retry_delay(attempt)
                print(f"  \033[33m[529 overloaded] retry {attempt+1}/{MAX_RETRIES},"
                        f" wait {delay:.1f}s\033[0m")
                time.sleep(delay)
                continue
            # Not transient -> re-raise for outer try/except
            raise
    raise RuntimeError(f"Max retries ({MAX_RETRIES}) exceeded")

def is_prompt_too_long_error(e: Exception) -> bool:
    """Check whether an API error indicates prompt/context too long."""
    msg = str(e).lower()
    return (("prompt" in msg and "long" in msg)
            or "prompt_is_too_long" in msg
            or "context_length_exceeded" in msg
            or "max_context_window" in msg)
    
def reactive_compact(messages: list) -> list:
    """Emergency compact — teaching version keeps last N messages.
    Real CC generates a compact summary via LLM, then retries with
    the compacted message list. Teaching version simplifies to tail
    retention since s08/s09 already cover LLM-based compact."""
    print("  \033[31m[reactive compact] trimming to last 5 messages\033[0m")
    tail = messages[-5:]
    # 裁剪起点不能是孤立的 tool 消息——它对应的 assistant(tool_calls) 可能已被裁掉
    while tail and tail[0].get("role") == "tool":
        tail = tail[1:]
    return [{"role": "user",
                "content": "[Reactive compact] Earlier conversation trimmed. "
                        "Continue from where you left off."}, *tail]


# ── Agent Loop ──
def agent_loop(messages: list, context: dict):
    """Main loop with error recovery — uses assembled system prompt."""
    system = get_system_prompt(context)
    state = RecoveryState()
    max_tokens = DEFAULT_MAX_TOKENS

    while True:
        request_messages = [{"role": "system", "content": system}] + messages
        try:
            response = with_retry(
                lambda mt=max_tokens, mdl=state.current_model:
                    client.chat.completions.create(model=mdl, messages=request_messages,
                                tools=TOOLS, tool_choice="auto", max_tokens=mt),
                state)
        except Exception as e:
            # Path 2: prompt_too_long -> reactive compact (once)
            if is_prompt_too_long_error(e):
                if not state.has_attempted_reactive_compact:
                    messages[:] = reactive_compact(messages)
                    state.has_attempted_reactive_compact = True
                    continue
                print("  \033[31m[unrecoverable] still too long after compact\033[0m")
                messages.append({"role": "assistant",
                                    "content": "[Error] Context too large, cannot continue."})
                return
            # Unrecoverable
            name = type(e).__name__
            print(f"  \033[31m[unrecoverable] {name}: {str(e)[:100]}\033[0m")
            messages.append({"role": "assistant",
                                "content": f"[Error] {name}: {str(e)[:200]}"})
            return

        choice = response.choices[0]
        msg = choice.message
        finish = choice.finish_reason  # OpenAI: "stop" / "length" / "tool_calls"

        # ── Path 1: max_tokens -> escalate or continue ──
        if finish == "length":
            # First escalation: don't append truncated output, retry same request
            if not state.has_escalated:
                max_tokens = ESCALATED_MAX_TOKENS
                state.has_escalated = True
                print(f"  \033[33m[max_tokens] escalating"
                        f" {DEFAULT_MAX_TOKENS} -> {ESCALATED_MAX_TOKENS}\033[0m")
                continue
            # Escalated yet still truncated: save truncated output + continuation prompt
            messages.append(msg.model_dump(exclude_none=True))
            if state.recovery_count < MAX_RECOVERY_RETRIES:
                messages.append({"role": "user", "content": CONTINUATION_PROMPT})
                state.recovery_count += 1
                print(f"  \033[33m[max_tokens] continuation"
                        f" {state.recovery_count}/{MAX_RECOVERY_RETRIES}\033[0m")
                continue
            print("  \033[31m[max_tokens] recovery limit reached\033[0m")
            return
        # Normal completion: append assistant response (keeps tool_calls)
        messages.append(msg.model_dump(exclude_none=True))
        if not msg.tool_calls:
            return
        # ── Tool execution (OpenAI style) ──
        for call in msg.tool_calls:
            print(f"\033[36m> {call.function.name}\033[0m")
            handler = TOOL_HANDLERS.get(call.function.name)
            try:
                args = json.loads(call.function.arguments)  # JSON string -> dict
                output = handler(**args) if handler else f"Unknown: {call.function.name}"
            except (json.JSONDecodeError, TypeError) as e:
                output = f"Error: invalid tool arguments: {e}"
            print(str(output)[:200])
            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": str(output),
            })
        context = update_context(context, messages)
        system = get_system_prompt(context)
        

if __name__ == "__main__":
    print("s11: error recovery")
    print("Enter a question, press Enter to send. Type q to quit.\n")
    history = []
    context = update_context({}, [])
    while True:
        try:
            query = input("\033[36ms11 >> \033[0m")
        except (EOFError, KeyboardInterrupt):
            break
        if query.strip().lower() in ("q", "exit", ""):
            break
        turn_start = len(history)
        history.append({"role": "user", "content": query})
        agent_loop(history, context)
        context = update_context(context, history)
        # assistant content 现在是纯字符串（含最终回答与错误信息）
        for msg in history[turn_start:]:
            if msg.get("role") == "assistant" and isinstance(msg.get("content"), str) and msg["content"]:
                print(msg["content"])
        print()