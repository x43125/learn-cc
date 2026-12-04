#!/usr/bin/env python3

# agent 核心：agent loop
# agent和问答机器人的区别是可以通过 agent loop 实现各种新的效果，比如调用工具，自己调用另一个 agent(也是工具的一种)等等
# 那么消息就有几种类别：用户消息，大模型输出，工具调用结果，且这些消息是发生在同一个 loop 内的，所以需要一个 messages 来承载

# 1、用户的问题作为第一条消息
# 2、将消息和工具定义一起发给 LLM
# 3、追加模型回答，检查它是否调用了工具，没调->结束
# 4、执行模型要求的工具，收集结果
# 5、把结果作为新的消息追加，回到第 2 步


import os,subprocess,json,ast,yaml,time,re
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

CURRENT_TODOS: list[dict] = []


# ========================== MEMORY ==========================
MEMORY_TYPES = ["user", "feedback", "project", "reference"]

# OpenAI 风格的纯文本 LLM 调用（不传 tools，摘要/提取类任务专用）
# 返回 message.content 字符串；模型可能返回 None（如拒答/截断），统一兜底为空串
def _llm_text(prompt: str, max_tokens: int) -> str:
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
    )
    content = response.choices[0].message.content
    return (content or "").strip()

# 写记忆文件
def write_memory_file(name: str, mem_type: str, description: str, body: str):
    """Write a single memory file with YAML frontmatter."""
    slug = name.lower().replace(" ", "-").replace("/", "-")
    filename = f"{slug}.md"
    filepath = MEMORY_DIR / filename
    filepath.write_text(
        f"---\nname: {name}\ndescription: {description}\ntype: {mem_type}\n---\n\n{body}\n"
    )
    _rebuild_index()
    return filepath

# 重建索引
def _rebuild_index():
    """Rebuild MEMORY.md index from all memory files."""
    lines = []
    for f in sorted(MEMORY_DIR.glob("*.md")):
        if f.name == "MEMORY.md":
            continue
        raw = f.read_text()
        meta, body = _parse_frontmatter(raw)
        name = meta.get("name", f.stem)
        desc = meta.get("description", body.split("\n")[0][:80])
        lines.append(f"- [{name}]({f.name}) — {desc}")
    MEMORY_INDEX.write_text("\n".join(lines) + "\n" if lines else "")

# 阅读记忆索引
def read_memory_index() -> str:
    """Read MEMORY.md index (injected into SYSTEM every turn)."""
    if not MEMORY_INDEX.exists():
        return ""
    text = MEMORY_INDEX.read_text().strip()
    return text if text else ""
    
# 阅读某记忆
def read_memory_file(filename: str) -> str | None:
    """Read a single memory file's full content."""
    path = MEMORY_DIR / filename
    if not path.exists():
        return None
    return path.read_text()

# 列出所有的记忆文件
def list_memory_files() -> list[dict]:
    """List all memory files with metadata."""
    result = []
    for f in sorted(MEMORY_DIR.glob("*.md")):
        if f.name == "MEMORY.md":
            continue
        raw = f.read_text()
        meta, body = _parse_frontmatter(raw)
        result.append({
            "filename": f.name,
            "name": meta.get("name", f.stem),
            "description": meta.get("description", ""),
            "type": meta.get("type", "user"),
            "body": body,
        })
    return result

# 根据传入的最近消息 list，提取出相关的记忆文件返回
def select_relevant_memories(messages: list, max_items: int = 5) -> list[str]:
    """Select relevant memory filenames by matching recent conversation against
    memory names/descriptions. Uses a simple LLM call (or falls back to keyword
    matching on name+description)."""
    files = list_memory_files()
    if not files:
        return []
    # Collect recent user text for context
    recent_texts = []
    for msg in reversed(messages):
        if msg.get("role") == "user":
            content = msg.get("content", "")
            if isinstance(content, list):
                content = " ".join(
                    str(getattr(b, "text", "")) for b in content
                    if getattr(b, "type", None) == "text"
                )
            if isinstance(content, str):
                recent_texts.append(content)
            if len(recent_texts) >= 3:
                break
    recent = " ".join(reversed(recent_texts))[:2000]
    if not recent.strip():
        return []
    # Build catalog of name + description for LLM to choose from
    catalog_lines = []
    for i, f in enumerate(files):
        catalog_lines.append(f"{i}: {f['name']} — {f['description']}")
    catalog = "\n".join(catalog_lines)
    prompt = (
        "Given the recent conversation and the memory catalog below, "
        "select the indices of memories that are clearly relevant. "
        "Return ONLY a JSON array of integers, e.g. [0, 3]. "
        "If none are relevant, return [].\n\n"
        f"Recent conversation:\n{recent}\n\n"
        f"Memory catalog:\n{catalog}"
    )
    try:
        text = _llm_text(prompt, max_tokens=200)
        # Extract JSON array from response
        match = re.search(r'\[.*?\]', text, re.DOTALL)
        if match:
            indices = json.loads(match.group())
            selected = []
            for idx in indices:
                if isinstance(idx, int) and 0 <= idx < len(files):
                    selected.append(files[idx]["filename"])
                    if len(selected) >= max_items:
                        break
            return selected
    except Exception:
        pass
    # Fallback: keyword matching on name + description
    keywords = [w.lower() for w in recent.split() if len(w) > 3]
    selected = []
    for f in files:
        text = (f["name"] + " " + f["description"]).lower()
        if any(kw in text for kw in keywords):
            selected.append(f["filename"])
            if len(selected) >= max_items:
                break
    return selected

# 加载记忆
def load_memories(messages: list) -> str:
    """Load relevant memory content for injection into context."""
    selected_files = select_relevant_memories(messages)
    if not selected_files:
        return ""
    parts = ["<relevant_memories>"]
    for filename in selected_files:
        content = read_memory_file(filename)
        if content:
            parts.append(content)
    parts.append("</relevant_memories>")
    return "\n\n".join(parts)

# 从记忆里提取记忆
def extract_memories(messages: list):
    """Extract new memories from recent dialogue. Runs after each turn."""
    # Collect recent conversation text
    dialogue_parts = []
    for msg in messages[-10:]:
        role = msg.get("role", "?")
        content = msg.get("content", "")
        if isinstance(content, list):
            content = " ".join(
                str(getattr(b, "text", "")) for b in content
                if getattr(b, "type", None) == "text"
            )
        if isinstance(content, str) and content.strip():
            dialogue_parts.append(f"{role}: {content}")
    dialogue = "\n".join(dialogue_parts)
    if not dialogue.strip():
        return
    # Check existing memories to avoid duplicates
    existing = list_memory_files()
    existing_desc = "\n".join(f"- {m['name']}: {m['description']}" for m in existing) if existing else "(none)"
    prompt = (
        "Extract user preferences, constraints, or project facts from this dialogue.\n"
        "Return a JSON array. Each item: {name, type, description, body}.\n"
        "- name: short kebab-case identifier (e.g. 'user-preference-tabs')\n"
        "- type: one of 'user' (user preference), 'feedback' (guidance), "
        "'project' (project fact), 'reference' (external pointer)\n"
        "- description: one-line summary for index lookup\n"
        "- body: full detail in markdown\n"
        "If nothing new or already covered by existing memories, return [].\n\n"
        f"Existing memories:\n{existing_desc}\n\n"
        f"Dialogue:\n{dialogue[:4000]}"
    )
    try:
        text = _llm_text(prompt, max_tokens=800)
        # Extract JSON array from response
        match = re.search(r'\[.*\]', text, re.DOTALL)
        if not match:
            return
        items = json.loads(match.group())
        if not items:
            return
        count = 0
        for mem in items:
            name = mem.get("name", f"memory_{int(time.time())}")
            mem_type = mem.get("type", "user")
            desc = mem.get("description", "")
            body = mem.get("body", "")
            if desc and body:
                write_memory_file(name, mem_type, desc, body)
                count += 1
        if count:
            print(f"\n\033[33m[Memory: extracted {count} new memories]\033[0m")
    except Exception:
        pass
    
CONSOLIDATE_THRESHOLD = 10

# 更新、迭代记忆
def consolidate_memories():
    """Merge duplicate/stale memories. Triggered when file count ≥ threshold."""
    files = list_memory_files()
    if len(files) < CONSOLIDATE_THRESHOLD:
        return
    catalog = "\n\n".join(
        f"## {f['filename']}\nname: {f['name']}\ndescription: {f['description']}\n{f['body']}"
        for f in files
    )
    prompt = (
        "Consolidate the following memory files. Rules:\n"
        "1. Merge duplicates into one\n"
        "2. Remove outdated/contradicted memories\n"
        "3. Keep the total under 30 memories\n"
        "4. Preserve important user preferences above all\n"
        "Return a JSON array. Each item: {name, type, description, body}.\n\n"
        f"{catalog[:16000]}"
    )
    try:
        text = _llm_text(prompt, max_tokens=3000)
        match = re.search(r'\[.*\]', text, re.DOTALL)
        if not match:
            return
        items = json.loads(match.group())
        # 关键防线：模型返回 [] 或非 list 时直接放弃，
        # 否则下面的删除逻辑会把所有记忆清空且没有新文件补回
        if not isinstance(items, list) or not items:
            return
        # Remove old memory files (keep MEMORY.md)
        for f in MEMORY_DIR.glob("*.md"):
            if f.name != "MEMORY.md":
                f.unlink()
        for mem in items:
            name = mem.get("name", f"memory_{int(time.time())}")
            mem_type = mem.get("type", "user")
            desc = mem.get("description", "")
            body = mem.get("body", "")
            if desc and body:
                write_memory_file(name, mem_type, desc, body)
        print(f"\n\033[33m[Memory: consolidated {len(files)} → {len(items)} memories]\033[0m")
    except Exception:
        pass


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
    index = read_memory_index()
    memories_section = f"\n\nMemories available:\n{index}" if index else ""

    return (
        f"You are a coding agent at {WORKDIR}."
        f"Skills available:\n{catalog}\n"
        "Use load_skill to get full details when needed."
        f"{memories_section}\n"
        "Relevant memories are injected below. Respect user preferences from memory.\n"
        "When the user says 'remember' or expresses a clear preference, extract it as a memory.\n"
        "Before starting any multi-step task, use todo_write to plan your steps. \n"
        "Update status as you go.\n"
        "For complex sub-problems, use the task tool to spawn a subagent."
    )
    
SYSTEM = build_system()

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


# ========================== Context compact ==========================
# gemma4:e4b 默认 num_ctx=4096 token，约 1.2 万字符就爆上下文；
# 8000 字符（≈2.5k token）给 system+工具定义+回复留余量
CONTEXT_LIMIT = 8000
KEEP_RECENT = 3
PERSIST_THRESHOLD = 30000

def estimate_size(msgs): return len(str(msgs))

# 注意：本文件走 ZhipuAiClient 的 OpenAI 兼容协议，消息形态是：
#   assistant: {"role": "assistant", "content": ..., "tool_calls": [{"id", "function", ...}]}
#   tool 结果: {"role": "tool", "tool_call_id": ..., "content": ...}
# 不要混用 Anthropic 的 content blocks（type == "tool_use" / "tool_result"）。
def _message_has_tool_use(msg):
    """assistant 消息是否携带 tool_calls（model_dump(exclude_none=True) 会去掉空值）"""
    if msg.get("role") != "assistant":
        return False
    return bool(msg.get("tool_calls"))

def _is_tool_result_message(msg):
    """工具结果是独立的 role='tool' 消息，不是 user 消息里的 content block"""
    return msg.get("role") == "tool"

# 1、上下文直接裁剪 snip_compact 
#   比如粗暴地设置一个数量50 轮，超过50轮对话的，则将除「前3条和后47条」都删掉
def snip_compact(messages, max_messages = 5):
    if len(messages) <= max_messages:
        return messages
    
    # 删掉第 4 和第倒数第 47 条之间的数据
    head_end, tail_start = 3, len(messages) - (max_messages - 3)
    # 不能吧 too_use和 tool_result拆开
    if _message_has_tool_use(messages[head_end - 1]):
        while head_end < len(messages) and _is_tool_result_message(messages[head_end]):
            head_end += 1
    if _is_tool_result_message(messages[tail_start]) and _message_has_tool_use(messages[tail_start - 1]):
        tail_start -= 1
    snipped = tail_start - head_end
    # 边界保护可能把 head_end 推过 tail_start；此时无消息可裁，原样返回，
    # 否则会插入负数占位符并重复保留 tool 结果。
    if snipped <= 0:
        return messages
    placeholder = {"role": "user", "content": f"[snipped {snipped} messages from conversation middle]"}
    messages[:] = messages[:head_end] + [placeholder] + messages[tail_start:]

    return messages
    
# 2、旧工具结果用占位符替换 micro_compact
def collect_tool_results(messages):
    """收集所有工具结果。OpenAI 格式下每条 role='tool' 消息就是一个结果。"""
    return [msg for msg in messages if msg.get("role") == "tool"]

def micro_compact(messages):
    # 提取消息里所有工具结果（独立 role='tool' 消息）
    tool_results = collect_tool_results(messages)
    # 保留最近几条
    if len(tool_results) <= KEEP_RECENT:
        return messages

    for msg in tool_results[:-KEEP_RECENT]:
        content = msg.get("content", "")
        if isinstance(content, str) and len(content) > 120:
            # 只缩小 content，不能删消息——每个 tool_call_id 都要有对应结果
            msg["content"] = "[Earlier tool result compacted. Re-run if needed.]"
    return messages

# 3、大的结果落盘 tool_result_budget
def persist_large_output(tool_use_id, output):
    if len(output) <= PERSIST_THRESHOLD: return output
    TOOL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = TOOL_RESULTS_DIR / f"{tool_use_id}.txt"
    if not path.exists(): path.write_text(output)
    return f"<persisted-output>\nFull output: {path}\nPreview:\n{output[:2000]}\n</persisted-output>"

def tool_result_budget(messages, max_bytes=200_00):
    # OpenAI 格式：工具结果是消息列表末尾连续的 role='tool' 消息，
    # 每条带 tool_call_id。只能替换 content，不能删消息，否则协议对不上。
    tail = []
    for msg in reversed(messages):
        if msg.get("role") == "tool":
            tail.append(msg)
        else:
            break
    if not tail: return messages
    total = sum(len(str(m.get("content", ""))) for m in tail)
    if total <= max_bytes: return messages
    ranked = sorted(tail, key=lambda m: len(str(m.get("content", ""))), reverse=True)
    for msg in ranked:
        if total <= max_bytes: break
        content = str(msg.get("content", ""))
        if len(content) <= PERSIST_THRESHOLD: continue
        tid = msg.get("tool_call_id", "unknown")
        msg["content"] = persist_large_output(tid, content)
        total = sum(len(str(m.get("content", ""))) for m in tail)
    return messages

# 4、LLM 摘要
# 当前三部做完后，可能在长时间工作之后，上下文依然可能超出限制，这个时候就需要通过大模型总结来压缩聊天记录
# 4.1 保存transcript：将完整历史对话保存起来
# 4.2 LLM 生成摘要
# 4.3 替换消息列表

# 熔断器：连续失败 3 次后停止重试，防止死循环浪费 API 调用。

def write_transcript(messages):
    TRANSCRIPT_DIR.mkdir(parents=True, exist_ok=True)
    path = TRANSCRIPT_DIR / f"transcript_{int(time.time())}.jsonl"
    with path.open("w") as f:
        for msg in messages: f.write(json.dumps(msg, default=str) + "\n")
    return path

def summarize_history(messages):
    conversation = json.dumps(messages, default=str)[:80000]
    prompt = ("Summarize this coding-agent conversation so work can continue.\n"
            "Preserve: 1. current goal, 2. key findings/decisions, 3. files read/changed, "
            "4. remaining work, 5. user constraints.\nBe compact but concrete.\n\n" + conversation)
    # 摘要只要文本：传 tools + tool_choice="auto" 可能让模型返回 tool_calls 而没有文本
    response = client.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": prompt}])
    content = response.choices[0].message.content
    if isinstance(content, str):
        return content.strip() or "(empty summary)"
    # 兼容 content 被拆成 blocks 的情况（dict 或 SDK 对象）
    parts = []
    for block in (content or []):
        if isinstance(block, dict):
            if block.get("type") == "text":
                parts.append(block.get("text", ""))
        elif getattr(block, "type", None) == "text":
            parts.append(getattr(block, "text", ""))
    return "\n".join(parts).strip() or "(empty summary)"

def compact_history(messages):
    write_transcript(messages)                    # 先保存完整对话
    summary = summarize_history(messages)          # LLM 生成摘要
    # system 里有 skill catalog 和角色约束，压缩后必须保留，否则 agent 不知道自己能做什么
    system_msgs = [m for m in messages if m.get("role") == "system"]
    return [*system_msgs, {"role": "user", "content": f"[Compacted]\n\n{summary}"}]

def reactive_compact(messages):
    write_transcript(messages)
    summary = summarize_history(messages)
    tail_start = max(0, len(messages) - 5)
    # 不能把 tool 结果和它的 assistant tool_calls 切开：
    # 若切点落在 tool 消息上，一路前退到非 tool 消息（即发起调用的 assistant）。
    while tail_start > 0 and _is_tool_result_message(messages[tail_start]):
        tail_start -= 1
    # 只保留切点之前的 system，避免和 tail 里的 system 重复
    system_msgs = [m for i, m in enumerate(messages)
                    if m.get("role") == "system" and i < tail_start]
    return [*system_msgs,
            {"role": "user", "content": f"[Reactive compact]\n\n{summary}"},
            *messages[tail_start:]]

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
    },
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

def reload_system(messages):
    # messages[0] 必须是 {"role": "system", "content": ...} 的 dict，
    # 直接赋字符串会破坏 OpenAI 消息格式导致 API 报错
    new_system = {"role": "system", "content": build_system()}
    if messages and messages[0].get("role") == "system":
        messages[0] = new_system
    else:
        messages.insert(0, new_system)
    return messages


# ========================== Agent Loop ==========================
MAX_REACTIVE_RETRIES = 1  # retry limit for reactive compact
def agent_loop(messages):
    # s09: inject relevant memory content into the current user turn
    memories_content = load_memories(messages)
    memory_turn = len(messages) - 1 if messages and isinstance(messages[-1].get("content"), str) else None

    # 更新SYSTEM
    reload_system(messages)

    global rounds_since_todo
    rounds_since_todo = 0
    reactive_retries = 0

    while True:
        # 深拷贝快照：后面 micro_compact 会原地改 tool 结果的 content，
        # 浅拷贝（直接引用 dict）会让 extract_memories 拿到已被压缩的内容
        pre_compress = [json.loads(json.dumps(m, default=str)) if isinstance(m, dict) else m for m in messages]
        
        # 开始前先执行四个预处理器
        # 顺序：budget 先跑，确保大内容落盘后再做占位和裁剪
        messages[:] = tool_result_budget(messages)
        messages[:] = snip_compact(messages)
        messages[:] = micro_compact(messages)
        
        # 还是不够的话，则调大模型压缩
        if estimate_size(messages) > CONTEXT_LIMIT:
            messages[:] = compact_history(messages)
        
        if rounds_since_todo >= 3 and messages:
            messages.append({"role": "user", "content": "<reminder>Update your todos.</reminder>"})
            rounds_since_todo = 0
        
        # 将消息组发给大模型，得到大模型的返回内容
        try:
            
            request_messages = messages
            if memories_content and memory_turn is not None and memory_turn < len(messages):
                request_messages = messages.copy()
                request_messages[memory_turn] = {
                    **messages[memory_turn],
                    "content": memories_content + "\n\n" + messages[memory_turn]["content"],
                }
            # 必须发 request_messages（含注入记忆的副本），
            # 原代码发的是 messages，注入逻辑等于没生效
            response = client.chat.completions.create(model=MODEL, messages=request_messages, tools=TOOLS, tool_choice="auto")
            reactive_retries = 0
        except Exception as e:
            if ("prompt_too_long" in str(e).lower() or "too many tokens" in str(e).lower()) and reactive_retries < MAX_REACTIVE_RETRIES:
                print("[reactive compact]")
                messages[:] = reactive_compact(messages)
                reactive_retries += 1
                continue
            raise
            
        # 将大模型返回的内容，加到消息组，用于下一次发给大模型
        # 必须保留 tool_calls 字段，否则后面回传工具结果时协议对不上
        msg = response.choices[0].message

        messages.append(msg.model_dump(exclude_none=True))

        # 如果不需要用工具则返回
        if not msg.tool_calls:
            # s09: extract from pre-compression snapshot for full fidelity
            extract_memories(pre_compress)
            consolidate_memories()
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
            
            # # 挪到handler里
            if function_name == "compact":
                messages[:] = compact_history(messages)
                messages.append({"role": "user", "content": "Compacted. History summarized."})
                break  # 结束当前 turn，用压缩后的上下文开始新一轮


# ========================== MAIN ==========================
if __name__ == "__main__":
    print("s09: memory")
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