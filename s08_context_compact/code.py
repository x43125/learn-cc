#!/usr/bin/env python3

# agent 核心：agent loop
# agent和问答机器人的区别是可以通过 agent loop 实现各种新的效果，比如调用工具，自己调用另一个 agent(也是工具的一种)等等
# 那么消息就有几种类别：用户消息，大模型输出，工具调用结果，且这些消息是发生在同一个 loop 内的，所以需要一个 messages 来承载

# 1、用户的问题作为第一条消息
# 2、将消息和工具定义一起发给 LLM
# 3、追加模型回答，检查它是否调用了工具，没调->结束
# 4、执行模型要求的工具，收集结果
# 5、把结果作为新的消息追加，回到第 2 步


import os,subprocess,json,ast,yaml
from zai import ZhipuAiClient
from pathlib import Path

# ========================== BASE CONFIG ==========================
try:
    import readline
    # macOS 的 libedit 在处理中文输入时有退格问题，这四行修复它
    readline.parse_and_bind('set bind-tty-special-chars off')
    readline.parse_and_bind('set input-meta on')
    readline.parse_and_bind('set output-meta on')
    readline.parse_and_bind('set convert-meta off')
except ImportError:
    pass

# 声明 大模型client
# client = ZhipuAiClient(api_key=os.environ["ZHIPU_API_KEY"])

# 模型选择
# MODEL = os.environ["ZHIPU_MODEL_ID"]
# MODEL = "glm-4.5-flash"
# MODEL = "glm-4.5"

WORKDIR = Path.cwd()
SKILLS_DIR = WORKDIR / "skills"
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")
client = ZhipuAiClient(api_key="ollama", base_url=OLLAMA_BASE_URL, max_retries=0)
MODEL = os.environ.get("OLLAMA_MODEL", "gemma4:e4b")
CURRENT_TODOS: list[dict] = []

# ========================== TOOLBOX ==========================

# ========================== SKILL ==========================
# 1、skill 通过字典映射来减少prompt，原先要将每一个skill的完整流程全放到prompt里，传给AI，每个skill假设2000token，10个就是2万token
# 2、不管用不用得到都要塞进去
# 3、为了减少token消耗，也为了节省上下文，现在将skill提取出一个映射，只把key放到prompt里，减少空间占用。需要用的时候，再通过key查询具体的skill内容，再使用
# 4、假设key只有200token，那就节约了90%的token和空间
# 5、所以skill的格式：name, description, content
# 6、所以涉及到的方法：scan_skills 扫描所有的skill, list_skills 输出所有skill（简洁版）, load_skill（大模型决定使用某个skill的时候调用）
# 7、流程：启动时加载并注入所有skill，到system prompt

# 解析md文件内容，返回一个二元组
def _parse_frontmatter(text: str) -> tuple[dict, str]:
    """Parse YAML frontmatter from SKILL.md. Returns (meta, body)."""
    if not text.startswith("---"):
        return {}, text
    parts = text.split("---", 2)
    if len(parts) < 3:
        return {}, text
    try:
        # md格式：
        '''
        ---
        name: apollo-config-reader
        description: Reads configurations from the Apollo configuration center (dcc.enmonster.com). Use when the user asks to read, view, check, query, or export Apollo config, mentions configuration center (配置中心), config items, namespace, or a specific AppId, or needs to compare configs across services.
        ---

        # Apollo Configuration Reader
        正文
        '''
        meta = yaml.safe_load(parts[1]) or {}
    except yaml.YAMLError:
        meta = {}
    return meta, parts[2].strip()

SKILL_REGISTRY: dict[str, dict] = {}

# 读取 skill 路径
def _scan_skills():
    """Scan skills/ dir, populate SKILL_REGISTRY with name/description/content."""
    if not SKILLS_DIR.exists():
        print("skill dir not exists")
        return
    
    for d in sorted(SKILLS_DIR.iterdir()):
        if not d.is_dir():
            continue
        
        manifest = d / "SKILL.md"
        if manifest.exists():
            raw = manifest.read_text()
            meta, body = _parse_frontmatter(raw)
            name = meta.get("name", d.name)
            desc = meta.get("description", raw.split("\n")[0].lstrip("#").strip())
            SKILL_REGISTRY[name] = {"name": name, "description": desc, "content": raw}

_scan_skills()

# 列出所有的skill
def list_skills() -> str:
    """List all skills (name + one-line description)."""
    if not SKILL_REGISTRY:
        return "(no skills found)"
    return "\n".join(f"- **{s['name']}**: {s['description']}" for s in SKILL_REGISTRY.values())

# 加载 skill
def build_system() -> str:
    """Build SYSTEM prompt with skill catalog injected at startup."""
    catalog = list_skills()
    return (
        f"You are a coding agent at {WORKDIR}. "
        f"Skills available:\n{catalog}\n"
        "Use load_skill to get full details when needed."
    )
    
SYSTEM = build_system()

# base system prompt -> move to build_system
# SYSTEM =(
#     f"You are a coding agent at {WORKDIR}. "
#     "For complex sub-problems, use the task tool to spawn a subagent."
# )

SUB_SYSTEM = (
    f"You are a coding agent at {WORKDIR}. "
    "Complete the task you were given, then return a concise summary. "
    "Do not delegate further."
)

# ========================== TOOLS ==========================
def safe_path(p: str) -> Path:
    path = (WORKDIR / p).resolve()
    if not path.is_relative_to(WORKDIR):
        raise ValueError(f"Path escapes workspace: {p}")
    return path

def run_bash(command: str) -> str:
    dangerous = ["rm -rf /", "sudo", "shutdown", "reboot", "> /dev/"]
    if any(d in command for d in dangerous):
        return "Error: Dangerous command blocked"
    try:
        r = subprocess.run(command, shell=True, cwd=WORKDIR,
                            capture_output=True, text=True,
                            encoding="utf-8", errors="replace", timeout=120)
        out = (r.stdout + r.stderr).strip()
        return out[:50000] if out else "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: Timeout (120s)"
    except (FileNotFoundError, OSError) as e:
        return f"Error: {e}"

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
    
def run_edit(path: str, old_text: str, new_text: str) -> str:
    try:
        file_path = safe_path(path)
        text = file_path.read_text()
        if old_text not in text:
            return f"Error: text not found in {path}"
        file_path.write_text(text.replace(old_text, new_text, 1))
        return f"Edited {path}"
    except Exception as e:
        return f"Error: {e}"
    
def run_glob(pattern: str) -> str:
    import glob as g
    try:
        results = []
        for match in g.glob(pattern, root_dir=WORKDIR):
            if (WORKDIR / match).resolve().is_relative_to(WORKDIR):
                results.append(match)
        return "\n".join(results) if results else "(no matches)"
    except Exception as e:
        return f"Error: {e}"
    
# 格式化todos
def _normalize_todos(todos):
    if isinstance(todos, str):
        try:
            todos = json.loads(todos)
        except json.JSONDecodeError:
            try:
                todos = ast.literal_eval(todos)
            except (SyntaxError, ValueError):
                return None, "Error: todos must be a list or JSON array string"
    if not isinstance(todos, list):
        return None, "Error: todos must be a list"
    for i, t in enumerate(todos):
        if not isinstance(t, dict):
            return None, f"Error: todos[{i}] must be an object"
        if "content" not in t or "status" not in t:
            return None, f"Error: todos[{i}] missing 'content' or 'status'"
        if t["status"] not in ("pending", "in_progress", "completed"):
            return None, f"Error: todos[{i}] has invalid status '{t['status']}'"
    return todos, None
        
def run_todo_write(todos: list) -> str:
    global CURRENT_TODOS
    todos, error = _normalize_todos(todos)
    if error:
        return error
    CURRENT_TODOS = todos
    lines = ["\n\033[33m## Current Tasks\033[0m"]
    for t in CURRENT_TODOS:
        icon = {"pending": " ", "in_progress": "\033[36m▸\033[0m", "completed": "\033[32m✓\033[0m"}[t["status"]]
        lines.append(f"  [{icon}] {t['content']}")
    print("\n".join(lines))
    return f"Updated {len(CURRENT_TODOS)} tasks"

def extract_text(content) -> str:
    """Extract text from message content blocks."""
    if not isinstance(content, list):
        return str(content)
    return "\n".join(getattr(b, "text", "") for b in content if getattr(b, "type", None) == "text")

# ========================== SUB_AGENT ==========================
SUB_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command.",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read file contents.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["path"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write content to a file.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace exact text in a file once.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old_text": {"type": "string"}, "new_text": {"type": "string"}}, "required": ["path", "old_text", "new_text"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "glob",
            "description": "Find files matching a glob pattern.",
            "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}}, "required": ["pattern"]},
        },
    }
]

SUB_HANDLERS = {
    "bash": run_bash, 
    "read_file": run_read, 
    "write_file": run_write,
    "edit_file": run_edit, 
    "glob": run_glob,
}

def spawn_subagent(description: str) -> str:
    """Spawn a subagent with fresh messages[], return summary only."""
    print(f"\n\033[35m[Subagent spawned]\033[0m")
    messages = []
    messages.append({"role": "system", "content": SUB_SYSTEM})
    messages.append({"role": "user", "content": description})
    
    for _ in range(30):
        response = client.chat.completions.create(model=MODEL, messages=messages, tools=SUB_TOOLS, tool_choice="auto")
        msg = response.choices[0].message
        messages.append(msg.model_dump(exclude_none=True))
        # 如果不需要用工具则返回
        if not msg.tool_calls:
            break
        
        # 逐个执行工具调用，每条结果作为独立的 tool 消息回传
        for call in msg.tool_calls:
            function_name = call.function.name
            # OpenAI 风格：arguments 是 JSON 字符串，先解析成 dict，
            # 权限检查和参数分发都基于这个 dict
            try:
                args = json.loads(call.function.arguments)
            except json.JSONDecodeError as e:
                output = f"Error: invalid tool arguments: {e}"
                messages.append({"role": "tool","tool_call_id": call.id,"content": output,})
                continue
            
            # PreToolUse：返回非 None = 拦截，字符串作为拒绝原因回传给模型
            denied = trigger_hooks("PreToolUse", function_name, args)
            if denied:
                messages.append({"role": "tool", "tool_call_id": call.id, "content": denied})
                continue

            handler = SUB_HANDLERS.get(function_name)
            if not handler:
                output = f"Error: unknown tool: {function_name}"
            else:
                try:
                    output = handler(**args)
                except TypeError as e:
                    output = f"Error: invalid tool arguments: {e}"

            # PostToolUse：工具执行后（只观察，不拦截）
            trigger_hooks("PostToolUse", function_name, args, output)
            print(f"  \033[90m[sub] {function_name}: {str(output)[:100]}\033[0m")
            messages.append({"role": "tool","tool_call_id": call.id,"content": output,})
            
    # Issue 5: fallback if safety limit hit during tool_use
    result = extract_text(messages[-1]["content"])
    if not result:
        # last message is tool_result, look backwards for assistant text
        for msg in reversed(messages):
            if msg["role"] == "assistant":
                result = extract_text(msg["content"])
                if result:
                    break
        if not result:
            result = "Subagent stopped after 30 turns without final answer."
    print(f"\033[35m[Subagent done]\033[0m")
    return result  # only summary, entire message history discarded

# 加载技能
def load_skill(name: str) -> str:
    skill = SKILL_REGISTRY.get(name)
    if not skill:
        return f"Skill not found: {name}"
    return skill["content"]

# ========================== TOOLS ==========================    
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command.",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read file contents.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["path"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write content to a file.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace exact text in a file once.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old_text": {"type": "string"}, "new_text": {"type": "string"}}, "required": ["path", "old_text", "new_text"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "glob",
            "description": "Find files matching a glob pattern.",
            "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}}, "required": ["pattern"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "todo_write",
            "description": "Create and manage a task list for your current coding session.",
            "parameters": {"type": "object", "properties": {"todos": {"type": "array", "items": {"type": "object", "properties": {"content": {"type": "string"}, "status": {"type": "string", "enum": ["pending", "in_progress", "completed"]}}, "required": ["content", "status"]}}}, "required": ["todos"]}
        },
    },
    {
        "type": "function",
        "function":{
            "name": "task",
            "description": "Launch a subagent to handle a complex subtask. Returns only the final conclusion.",
            "parameters": {"type": "object", "properties": {"description": {"type": "string"}}, "required": ["description"]},
        }
    },
    {
        "type": "function",
        "function":{
            "name": "load_skill",
            "description": "Load the full content of a skill by name.",
            "parameters": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}
        }
    }
]

TOOL_HANDLERS = {
    "bash": run_bash, 
    "read_file": run_read, 
    "write_file": run_write,
    "edit_file": run_edit, 
    "glob": run_glob,
    "todo_write": run_todo_write, # 新增执行任务拆分工具
    "task": spawn_subagent,
    "load_skill": load_skill,
}

# # Add task tool to parent's tools
# TOOLS.append(
#     {
#         "type": "function",
#         "function":{
#             "name": "task",
#             "description": "Launch a subagent to handle a complex subtask. Returns only the final conclusion.",
#             "input_schema": {"type": "object", "properties": {"description": {"type": "string"}}, "required": ["description"]},
#         }
#     }
# )
# TOOL_HANDLERS["task"] = spawn_subagent

# ========================== HOOKS ==========================
HOOKS = {
    "UserPromptSubmit": [],
    "PreToolUse": [],
    "PostToolUse": [],
    "Stop": []
}

def register_hook(event: str, callback):
    HOOKS[event].append(callback)

def trigger_hooks(event: str, *args):
    for callback in HOOKS[event]:
        result = callback(*args)
        if result is not None:
            return result
    return None

# ========================== PERMISSION ==========================
# 01 - 直接拒绝
DENY_LIST = [
    "rm -rf /", "sudo", "shutdown", "reboot",
    "mkfs", "dd if=", "> /dev/sda",
]
DESTRUCTIVE = ["rm ", "> /etc/", "chmod 777"]

# 02 - 询问
PERMISSION_RULES = [
    {
        "tools": ["write_file", "edit_file"],
        "check": lambda args: not (WORKDIR / args.get("path", "")).resolve().is_relative_to(WORKDIR),
        "message": "Writing outside workspace",
    },
    {
        "tools": ["bash"],
        "check": lambda args: any(kw in args.get("command", "") for kw in ["rm ", "> /etc/", "chmod 777"]),
        "message": "Potentially destructive command",
    },
]

def permission_hook(tool_name: str, args: dict):
    if tool_name == "bash":
        command = args.get("command", "")
        for pattern in DENY_LIST:
            if pattern in command:
                print(f"\n\033[31m⛔ Blocked: '{pattern}'\033[0m")
                return "Permission denied by deny list"

        for kw in DESTRUCTIVE:
            if kw in command:
                print(f"\n\033[33m⚠  Potentially destructive command\033[0m")
                print(f"   Tool: {tool_name}({args})")
                choice = input("   Allow? [y/N] ").strip().lower()
                if choice not in ("y", "yes"):
                    return "Permission denied by user"
    if tool_name in ("write_file", "edit_file"):
        path = args.get("path", "")
        if not (WORKDIR / path).resolve().is_relative_to(WORKDIR):
            print(f"\n\033[33m⚠  Writing outside workspace\033[0m")
            print(f"   Tool: {tool_name}({args})")
            choice = input("   Allow? [y/N] ").strip().lower()
            if choice not in ("y", "yes"):
                return "Permission denied by user"
    return None

def log_hook(tool_name: str, args: dict):
    args_preview = str(list(args.values())[:2])[:60]
    print(f"\033[90m[HOOK] {tool_name}({args_preview})\033[0m")
    return None

def large_output_hook(tool_name: str, args: dict, output: str):
    """PostToolUse: warn on large output."""
    if len(output) > 100000:
        print(f"\033[33m[HOOK] ⚠ Large output from {tool_name}: {len(output)} chars\033[0m")
    return None

# UserPromptSubmit hook: log user input before it reaches the LLM
def context_inject_hook(query: str):
    print(f"\033[90m[HOOK] UserPromptSubmit: working in {WORKDIR}\033[0m")
    return None

# Stop hook: print summary when loop is about to exit
def summary_hook(messages: list):
    # OpenAI 风格里工具结果是独立的 role:"tool" 消息，直接按 role 统计
    tool_count = sum(1 for m in messages if m.get("role") == "tool")
    print(f"\033[90m[HOOK] Stop: session used {tool_count} tool calls\033[0m")
    return None

register_hook("UserPromptSubmit", context_inject_hook)
register_hook("PreToolUse", permission_hook)
register_hook("PreToolUse", log_hook)
register_hook("PostToolUse", large_output_hook)
register_hook("Stop", summary_hook)

# ========================== Agent Loop ==========================
def agent_loop(messages):
    global rounds_since_todo
    rounds_since_todo = 0
    while True:
        if rounds_since_todo >= 3 and messages:
            messages.append({"role": "user", "content": "<reminder>Update your todos.</reminder>"})
            rounds_since_todo = 0
        
        # 将消息组发给大模型，得到大模型的返回内容
        response = client.chat.completions.create(
                    model = MODEL, 
                    messages = messages,
                    tools=TOOLS, 
                    tool_choice="auto"
                )

        # 将大模型返回的内容，加到消息组，用于下一次发给大模型
        # 必须保留 tool_calls 字段，否则后面回传工具结果时协议对不上
        msg = response.choices[0].message

        messages.append(msg.model_dump(exclude_none=True))

        # 如果不需要用工具则返回
        if not msg.tool_calls:
            force = trigger_hooks("Stop", messages)
            if force:
                messages.append({"role": "user", "content": force})
            return

        rounds_since_todo += 1
        # 逐个执行工具调用，每条结果作为独立的 tool 消息回传
        for call in msg.tool_calls:
            function_name = call.function.name
            # OpenAI 风格：arguments 是 JSON 字符串，先解析成 dict，
            # 权限检查和参数分发都基于这个 dict
            try:
                args = json.loads(call.function.arguments)
            except json.JSONDecodeError as e:
                output = f"Error: invalid tool arguments: {e}"
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": output,
                })
                continue
            
            # PreToolUse：返回非 None = 拦截，字符串作为拒绝原因回传给模型
            denied = trigger_hooks("PreToolUse", function_name, args)
            if denied:
                messages.append({"role": "tool", "tool_call_id": call.id, "content": denied})
                continue

            handler = TOOL_HANDLERS.get(function_name)
            if not handler:
                output = f"Error: unknown tool: {function_name}"
            else:
                try:
                    output = handler(**args)
                except TypeError as e:
                    output = f"Error: invalid tool arguments: {e}"

            # PostToolUse：工具执行后（只观察，不拦截）
            trigger_hooks("PostToolUse", function_name, args, output)
            # 如果当前的工具调用就是调的 todo_write，则重置
            if function_name == "todo_write":
                rounds_since_todo = 0
            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": output,
            })
        
        
# ========================== MAIN ==========================
if __name__ == "__main__":
    print("s08: Hooks — extension logic on hooks, loop stays clean")
    print("Type a question, press Enter. Type q to quit.\n")
    
    history = []
    history.append({"role": "system", "content": SYSTEM})
    
    while True:
        try:
            query = input("\033[36ms01 >> \033[0m")
        except(EOFError, KeyboardInterrupt):
            break
        
        if query.strip().lower() in ("q", "exit", ""):
            break
        
        trigger_hooks("UserPromptSubmit", query)
        history.append({"role": "user", "content": query})
        agent_loop(history)
        # 最后一条是模型不再调工具时的最终回答
        answer = history[-1].get("content")
        if answer:
            print(answer)
        print()