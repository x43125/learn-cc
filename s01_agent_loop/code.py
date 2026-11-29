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

# system prompt
SYSTEM = f"You are a coding agent at {os.getcwd()}. Use bash to solve tasks. Act, don't explain."
    
# 供大模型熟悉的我们支持的工具
TOOLS = [
    {
        "type": "function",
        "function": {  # 格式
            "name": "bash",  # 名
            "description": "Run a shell command",  # 描述
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string"
                        }
                    },
                "required": ["command"]
            }  
        }
    }
]

def agent_loop(messages):
    while True:
        # 将消息组发给大模型，得到大模型的返回内容
        # 这是ant的声明方式
        # response = client.messages.create(
        #     model = MODEL, system = SYSTEM, messages = messages,
        #     tools = TOOLS, max_tokens = 8000,
        # )
        response = client.chat.completions.create(
                    model = MODEL, 
                    messages = messages,
                    tools=TOOLS, 
                    tool_choice="auto"
                )

        # 将大模型返回的内容，加到消息组，用于下一次发给大模型
        messages.append({"role": "assistant", "content": response.choices[0].message.content})
        
        # 如果不需要用工具则返回
        if not response.choices[0].message.tool_calls:
            return
        
        # 工具执行结果
        results = []
        for block in response.choices[0].message.tool_calls:
            # 执行工具
            output = run_bash(block.function.arguments)
            # 将返回值放到results
            results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": output
            })
                
        # 将工具的调用结果放到messages里
        messages.append({"role": "user", "content": results})
        

def run_bash(command) -> str:
    # 危险操作直接报错返回
    dangerous = ["rm -rf /", "sudo", "shutdown", "reboot", "> /dev/"]    
    if any(d in command for d in dangerous):
        return "Error: Dangerous command blocked"

    try:
        # 子进程执行
        r = subprocess.run(command, shell=True, cwd=os.getcwd(), capture_output=True, text=True, timeout=120)
        out = (r.stdout + r.stderr).strip()
        return out[:50000] if out else "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: Timeout(120s)"
    except (FileNotFoundError, OSError) as e:
        return f"Error: {e}"    
    
if __name__ == "__main__":
    print("s01: Agent Loop")
    print("输入问题，回车发送。输入 q 退出。\n")
    
    history = []
    history.append({"role": "system", "content": SYSTEM})
    
    while True:
        try:
            query = input("\033[36ms01 >> \033[0m")
        except(EOFError, KeyboardInterrupt):
            break
        
        if query.strip().lower() in ("q", "exit", ""):
            break
        
        history.append({"role": "user", "content": query})
        agent_loop(history)
        # 取最后一条消息就是大模型的最后的返回
        response_content = history[-1]["content"]
        if isinstance(response_content, list):
            for block in response_content:
                # if getattr(block, "type", None) == "test":
                print(block)
        else:
            print(response_content)
        print()