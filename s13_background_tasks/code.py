#!/usr/bin/env python3
"""
s13: Background Tasks — dispatch slow tools to daemon threads.
Run:  python s13_background_tasks/code.py
Need: pip install zai-sdk python-dotenv (local Ollama via OpenAI-compatible endpoint)
Changes from s12:
    - bash tool gains optional run_in_background flag (model-controlled)
    - is_slow_operation heuristic (install/build/test/deploy/...) as fallback
    - completed background results injected as <task_notification> user messages
    - OpenAI style throughout: tool_name + args dict, role:"tool" results
"""
import os, subprocess, json, random, time, threading
from pathlib import Path
from dataclasses import dataclass, asdict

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

TASKS_DIR = WORKDIR/".tasks"
TASKS_DIR.mkdir(exist_ok=True)

@dataclass
class Task: 
    id: str
    subject: str
    description: str
    status: str          # pending | in_progress | completed
    owner: str | None    # Agent name (multi-agent scenarios)
    blockedBy: list[str] # Dependency task IDs
    
def _task_path(task_id: str) -> Path:
    return TASKS_DIR / f"{task_id}.json"

def create_task(subject: str, description: str="", blockedBy: list[str] | None = None) -> Task:
    # 声明
    task = Task (
        id = f"task_{int(time.time())}_{random.randint(0, 9999):04d}",
        subject=subject,
        description=description,
        status="pending",
        owner=None,
        blockedBy=blockedBy or [],
    )
    # 持久化
    save_task(task)
    return task

def save_task(task: Task):
    _task_path(task.id).write_text(json.dumps(asdict(task), indent=2))

def load_task(task_id: str) -> Task:
    return Task(**json.loads(_task_path(task_id).read_text()))

def list_tasks() -> list[Task]:
    return [Task(**json.loads(p.read_text()))
            for p in sorted(TASKS_DIR.glob("task_*.json"))]

def get_task(task_id: str) -> str:
    """Return full task details as JSON."""
    task = load_task(task_id)
    return json.dumps(asdict(task), indent=2)

def can_start(task_id: str) -> bool:
    """Check if all blockedBy dependencies are completed.
    Missing dependencies are treated as blocked."""
    task = load_task(task_id)
    for dep_id in task.blockedBy:
        # 加载任务信息
        if not _task_path(dep_id).exists():
            return False
        # 判断任务状态
        if load_task(dep_id).status != "completed":
            return False
    return True

# 认领任务
def claim_task(task_id: str, owner: str = "agent") -> str:
    # 加载任务
    task = load_task(task_id)
    # 如果状态不是 pending，说明已被其他agent认领
    if task.status != "pending":
        return f"Task {task_id} is {task.status}, cannot claim"
    # 如果不能执行
    if not can_start(task_id):
        # 遍历判断依赖是否都是 completed
        deps = [d for d in task.blockedBy
                if not _task_path(d).exists() or load_task(d).status != "completed"]
        # 如果有哪些还是 blocked，则返回
        return f"Blocked by: {deps}"
    # 认领
    task.owner = owner
    # 状态变更
    task.status = "in_progress"
    # 持久化到本地
    save_task(task)
    # 打印
    print(f"  \033[36m[claim] {task.subject} → in_progress (owner: {owner})\033[0m")
    return f"Claimed {task.id} ({task.subject})"

# 完成任务
def complete_task(task_id: str) -> str:
    # 加载任务
    task = load_task(task_id)
    # 如果不是 in_progress，则说明出现了某问题，比如并发认领
    if task.status != "in_progress":
        return f"Task {task_id} is {task.status}, cannot complete"
    # 更改任务状态
    task.status = "completed"
    # 持久化
    save_task(task)
    # 找下游任务：pending 状态且所有依赖都已 completed
    unblocked = [t.subject for t in list_tasks()
                    if t.status == "pending" and t.blockedBy and can_start(t.id)]
    print(f"  \033[32m[complete] {task.subject} ✓\033[0m")
    msg = f"Completed {task.id} ({task.subject})"
    # 
    if unblocked:
        msg += f"\nUnblocked: {', '.join(unblocked)}"
        print(f"  \033[33m[unblocked] {', '.join(unblocked)}\033[0m")
    return msg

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
    "tools": "Available tools: bash, read_file, write_file, "
                "create_task, list_tasks, get_task, claim_task, complete_task.",
    "workspace": f"Working directory: {WORKDIR}",
    "memory": "Relevant memories are injected below when available.",
}

def assemble_system_prompt(context: dict) -> str:
    """Select and join prompt sections based on current context."""
    sections = [PROMPT_SECTIONS["identity"],
                PROMPT_SECTIONS["tools"],
                PROMPT_SECTIONS["workspace"]]
    # Conditional — memory loaded when MEMORY.md exists and has content
    memories = context.get("memories", "")
    if memories:
        sections.append(f"Relevant memories:\n{memories}")
    return "\n\n".join(sections)

_last_context_key = None
_last_prompt = None

def get_system_prompt(context: dict) -> str:
    global _last_context_key, _last_prompt
    key = json.dumps(context, sort_keys=True, ensure_ascii=False, default=str)
    if key == _last_context_key and _last_prompt:
        return _last_prompt
    
    _last_context_key = key
    _last_prompt = assemble_system_prompt(context)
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
    
def run_create_task(subject: str, description: str="", blockedBy: list[str] | None = None) -> str:
    task = create_task(subject, description, blockedBy)
    deps = f" (blockedBy: {', '.join(blockedBy)})" if blockedBy else ""
    print(f"  \033[34m[create] {task.subject}{deps}\033[0m")
    return f"Created {task.id}: {task.subject}{deps}"


def run_list_tasks() -> str:
    tasks = list_tasks()
    if not tasks:
        return "No tasks. Use create_task to add some."
    lines = []
    for t in tasks:
        icon = {"pending": "○", "in_progress": "●", "completed": "✓"}.get(t.status, "?")
        deps = f" (blockedBy: {', '.join(t.blockedBy)})" if t.blockedBy else ""
        owner = f" [{t.owner}]" if t.owner else ""
        lines.append(f"  {icon} {t.id}: {t.subject} "
                        f"[{t.status}]{owner}{deps}")
    return "\n".join(lines)

def run_get_task(task_id: str) -> str:
    try:
        return get_task(task_id)
    except FileNotFoundError:
        return f"Error: Task {task_id} not found"
    
def run_claim_task(task_id: str) -> str:
    return claim_task(task_id, owner="agent")

def run_complete_task(task_id: str) -> str:
    return complete_task(task_id)

TOOLS = [
    {
        "type": "function", 
        "function": {
            "name": "bash", 
            "description": "Run a shell command.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "run_in_background": {"type": "boolean",
                        "description": "Run in a background daemon thread; result delivered later."}},
                "required": ["command"]}}},
    {
        "type": "function", 
        "function": {
            "name": "read_file", 
            "description": "Read file contents.",
            "parameters": {
                "type": "object", 
                "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}},
                        "required": ["path"]}}},
    {
        "type": "function", 
        "function": {"name": "write_file", "description": "Write content to a file.",
        "parameters": {
            "type": "object", 
            "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"]}}},
    
    {"type": "function", "function": {
        "name": "create_task",
        "description": "Create a new task with optional blockedBy dependencies.",
        "parameters": {"type": "object",
                        "properties": {
                            "subject": {"type": "string"},
                            "description": {"type": "string"},
                            "blockedBy": {"type": "array", "items": {"type": "string"}}},
                        "required": ["subject"]}}},
    {"type": "function", "function": {
        "name": "list_tasks",
        "description": "List all tasks with status, owner, and dependencies.",
        "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {
        "name": "get_task",
        "description": "Get full details of a specific task by ID.",
        "parameters": {"type": "object",
                        "properties": {"task_id": {"type": "string"}},
                        "required": ["task_id"]}}},
    {"type": "function", "function": {
        "name": "claim_task",
        "description": "Claim a pending task. Sets owner, changes status to in_progress.",
        "parameters": {"type": "object",
                        "properties": {"task_id": {"type": "string"}},
                        "required": ["task_id"]}}},
    {"type": "function", "function": {
        "name": "complete_task",
        "description": "Complete an in-progress task. Reports unblocked downstream tasks.",
        "parameters": {"type": "object",
                        "properties": {"task_id": {"type": "string"}},
                        "required": ["task_id"]}}},
]

TOOL_HANDLERS = {
    "bash": run_bash, "read_file": run_read, "write_file": run_write,
    "create_task": run_create_task, "list_tasks": run_list_tasks,
    "get_task": run_get_task, "claim_task": run_claim_task,
    "complete_task": run_complete_task,
}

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
    
def is_slow_operation(tool_name: str, tool_input: dict) -> bool:
    if tool_name != "bash":
        return False
    
    cmd = tool_input.get("command", "").lower()
    slow_keywords = ["install", "build", "test", "deploy", "compile",
                        "docker build", "pip install", "npm install",
                        "cargo build", "pytest", "make"]
    return any(kw in cmd for kw in slow_keywords)
    
def should_run_background(tool_name: str, tool_input: dict) -> bool:
    """Model explicit request takes priority; fallback to heuristic."""
    if tool_input.get("run_in_background"):
        return True
    return is_slow_operation(tool_name, tool_input)
    
def execute_tool(tool_name: str, args: dict) -> str:
    """Execute a tool by name with a dict of args. OpenAI style (no block object)."""
    handler = TOOL_HANDLERS.get(tool_name)
    if not handler:
        return f"Unknown tool: {tool_name}"
    # run_in_background 是调度提示，不是 handler 的参数
    call_args = {k: v for k, v in args.items() if k != "run_in_background"}
    try:
        return handler(**call_args)
    except TypeError as e:
        return f"Error: invalid tool arguments: {e}"

# ── Background Tasks (s13 new) ──
_bg_counter = 0
background_tasks: dict[str, dict] = {}   # bg_id → {tool_call_id, command, status}
background_results: dict[str, str] = {}   # bg_id → output
background_lock = threading.Lock()


def start_background_task(tool_name: str, args: dict, tool_call_id: str) -> str:
    """Run tool in a daemon thread. Returns background task ID."""
    global _bg_counter
    _bg_counter += 1
    bg_id = f"bg_{_bg_counter:04d}"
    cmd = args.get("command", tool_name)
    def worker():
        try:
            result = execute_tool(tool_name, args)
        except Exception as e:
            result = f"Error: {type(e).__name__}: {e}"
        with background_lock:
            background_tasks[bg_id]["status"] = "completed"
            background_results[bg_id] = result
    with background_lock:
        background_tasks[bg_id] = {
            "tool_call_id": tool_call_id,
            "command": cmd,
            "status": "running",
        }
    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    print(f"  \033[33m[background] dispatched {bg_id}: {cmd[:40]}\033[0m")
    return bg_id

BACKGROUND_WAIT_SECONDS = float(os.environ.get("BACKGROUND_WAIT_SECONDS", "30"))

def wait_for_background(max_seconds: float | None = None):
    """教学版没有异步事件循环：短暂等待后台任务，确保结果能注入下一轮。
    生产环境应改成事件驱动（完成时主动唤醒 agent loop）。"""
    deadline = time.monotonic() + (BACKGROUND_WAIT_SECONDS if max_seconds is None else max_seconds)
    while True:
        with background_lock:
            pending = any(t["status"] == "running" for t in background_tasks.values())
        if not pending or time.monotonic() >= deadline:
            return
        time.sleep(0.2)

def collect_background_results() -> list[str]:
    """Collect completed background results as task_notification messages."""
    with background_lock:
        ready_ids = [bid for bid, task in background_tasks.items()
                     if task["status"] == "completed"]
    notifications = []
    for bg_id in ready_ids:
        with background_lock:
            task = background_tasks.pop(bg_id)
            output = background_results.pop(bg_id, "")
        summary = output[:200] if len(output) > 200 else output
        notifications.append(
            f"<task_notification>\n"
            f"  <task_id>{bg_id}</task_id>\n"
            f"  <status>completed</status>\n"
            f"  <command>{task['command']}</command>\n"
            f"  <summary>{summary}</summary>\n"
            f"</task_notification>")
        print(f"  \033[32m[background done] {bg_id}: "
              f"{task['command'][:40]} ({len(output)} chars)\033[0m")
    return notifications

# ── Agent Loop ──
def agent_loop(messages: list, context: dict):
    """Main loop — uses assembled system prompt, OpenAI style tool protocol."""
    system = get_system_prompt(context)

    while True:
        request_messages = [{"role": "system", "content": system}] + messages
        try:
            response = client.chat.completions.create(model=MODEL, messages=request_messages,
                                tools=TOOLS, tool_choice="auto", max_tokens=DEFAULT_MAX_TOKENS)
        except Exception as e:
            messages.append({
                "role": "assistant",
                "content": f"[Error] {type(e).__name__}: {e}"})
            return

        msg = response.choices[0].message
        # 必须先回存 assistant（含 tool_calls），否则 tool 消息没有对应声明，直接 400
        messages.append(msg.model_dump(exclude_none=True))
        if not msg.tool_calls:
            return

        for call in msg.tool_calls:
            function_name = call.function.name
            print(f"\033[36m> {function_name}\033[0m")

            # 无参工具（list_tasks）模型可能返回 ""，按 {} 处理
            try:
                args = json.loads(call.function.arguments or "{}")
                if not isinstance(args, dict):
                    raise ValueError("arguments must be a JSON object")
            except (json.JSONDecodeError, ValueError) as e:
                args = {}
                output = f"Error: invalid tool arguments: {e}"
                messages.append({"role": "tool", "tool_call_id": call.id, "content": output})
                continue

            if should_run_background(function_name, args):
                bg_id = start_background_task(function_name, args, call.id)
                output = (f"[Background task {bg_id} started] "
                          f"Command: {args.get('command', '')}. "
                          f"Result will be available when complete.")
            else:
                output = execute_tool(function_name, args)
                print(str(output)[:300])
            # OpenAI 协议：每条工具结果必须是一条独立 tool 消息
            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": str(output),
            })

        # 已完成后台任务的结果作为 user 消息注入，模型据此继续
        with background_lock:
            has_pending = any(t["status"] == "running" for t in background_tasks.values())
        if has_pending:
            print(f"  \033[33m[background] waiting up to {BACKGROUND_WAIT_SECONDS}s "
                    f"for running task(s)\033[0m")
            wait_for_background()
        bg_notifications = collect_background_results()
        for notif in bg_notifications:
            messages.append({"role": "user", "content": notif})
        if bg_notifications:
            print(f"  \033[32m[inject] {len(bg_notifications)} background "
                    f"notification(s)\033[0m")
        context = update_context(context, messages)
        system = get_system_prompt(context)


if __name__ == "__main__":
    print("s13: background tasks")
    print("Enter a question, press Enter to send. Type q to quit.\n")
    history = []
    context = update_context({}, [])
    while True:
        try:
            query = input("\033[36ms13 >> \033[0m")
        except (EOFError, KeyboardInterrupt):
            break
        if query.strip().lower() in ("q", "exit", ""):
            break
        history.append({"role": "user", "content": query})
        agent_loop(history, context)
        context = update_context(context, history)
        # assistant content 现在是纯字符串
        print(history[-1]["content"])
        print()