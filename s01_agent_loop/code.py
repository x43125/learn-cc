#!/usr/bin/env python3

# agent 核心：agent loop
# agent和问答机器人的区别是可以通过 agent loop 实现各种新的效果，比如调用工具，自己调用另一个 agent(也是工具的一种)等等
# 那么消息就有几种类别：用户消息，大模型输出，工具调用结果，且这些消息是发生在同一个 loop 内的，所以需要一个 messages 来承载

# 1、用户的问题作为第一条消息
# 2、将消息和工具定义一起发给 LLM
# 3、追加模型回答，检查它是否调用了工具，没调->结束
# 4、执行模型要求的工具，收集结果
# 5、把结果作为新的消息追加，回到第 2 步

import os
import subprocess
import json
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
client = ZhipuAiClient(api_key=os.environ["ZHIPU_API_KEY"])

# 模型选择
# MODEL = os.environ["ZHIPU_MODEL_ID"]
MODEL = "glm-4.5-flash"
# MODEL = "glm-4.5"

# system prompt
SYSTEM = f"You are a coding agent at {os.getcwd()}. Use bash to solve tasks. Act, don't explain."

WORKDIR = Path.cwd()

# ========================== 输出 ==========================
RESET = "\033[0m"
C_MODEL, C_CALL, C_RESULT, C_ERR = "\033[32m", "\033[33m", "\033[90m", "\033[31m"

def print_call(name: str, arguments: str):
    # arguments 原样打 JSON，观察模型行为主要看这个
    print(f"{C_CALL}>> {name}({arguments}){RESET}")

def print_result(output: str, max_lines: int = 20):
    lines = output.splitlines()
    if len(lines) > max_lines:  # 超长只留头尾
        output = ("\n".join(lines[: max_lines // 2])
                    + f"\n... ({len(lines) - max_lines} lines omitted) ..."
                    + "\n".join(lines[-(max_lines // 2) :]))
    color = C_ERR if output.startswith("Error") else C_RESULT
    print(f"{color}{output}{RESET}")

# ========================== TOOLS ==========================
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
    
def safe_path(p: str) -> Path:
    path = (WORKDIR / p).resolve()
    if not path.is_relative_to(WORKDIR):
        raise ValueError(f"Path escapes workspace: {p}")
    return path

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
]

TOOL_HANDLERS = {
    "bash": run_bash, 
    "read_file": run_read, 
    "write_file": run_write,
    "edit_file": run_edit, 
    "glob": run_glob,
}

# ========================== PERMISSION ==========================
# 01 - 直接拒绝
DENY_LIST = [
    "rm -rf /", "sudo", "shutdown", "reboot",
    "mkfs", "dd if=", "> /dev/sda",
]
DESTRUCTIVE = ["rm ", "> /etc/", "chmod 777"]

def check_deny_list(command: str) -> str | None:
    for pattern in DENY_LIST:
        if pattern in command:
            return f"Blocked: '{pattern}' is on the deny list"
    
    return None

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

def check_rules(tool_name: str, args: dict) -> str | None:
    for rule in PERMISSION_RULES:
        if tool_name in rule["tools"] and rule["check"](args):
            return rule["message"]
    return None

# 03 - 等待用户输入
def ask_user(tool_name: str, args: dict, reason: str) -> str:
    print(f"\n⚠  {reason}")
    print(f"   Tool: {tool_name}({args})")
    choice = input("   Allow? [y/N] ").strip().lower()
    return "allow" if choice in ("y", "yes") else "deny"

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
    while True:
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

        # 模型这轮“想了什么、要调什么”
        if msg.tool_calls and msg.content:
            print(f"{C_MODEL}{msg.content}{RESET}")   # 调工具前的话
        for call in (msg.tool_calls or []):
            print_call(call.function.name, call.function.arguments)

        messages.append(msg.model_dump(exclude_none=True))

        # 如果不需要用工具则返回
        if not msg.tool_calls:
            force = trigger_hooks("Stop", messages)
            if force:
                messages.append({"role": "user", "content": force})
            return

        # 逐个执行工具调用，每条结果作为独立的 tool 消息回传
        for call in msg.tool_calls:
            function_name = call.function.name
            # OpenAI 风格：arguments 是 JSON 字符串，先解析成 dict，
            # 权限检查和参数分发都基于这个 dict
            try:
                args = json.loads(call.function.arguments)
            except json.JSONDecodeError as e:
                output = f"Error: invalid tool arguments: {e}"
                print_result(output)
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": output,
                })
                continue
            
            # PreToolUse：返回非 None = 拦截，字符串作为拒绝原因回传给模型
            denied = trigger_hooks("PreToolUse", function_name, args)
            if denied:
                print_result(denied)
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
            print_result(output)
            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": output,
            })
        
        
# ========================== MAIN ==========================
if __name__ == "__main__":
    print("s04: Hooks — extension logic on hooks, loop stays clean")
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