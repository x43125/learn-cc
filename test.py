from zai import ZhipuAiClient

# 初始化客户端
client = ZhipuAiClient(api_key="dac17ff99ec944fca1838c4fa1685ff4.DuP9jfmMZM6rOzxg")

# 创建聊天完成请求
response = client.chat.completions.create(
    model="glm-4.5-flash",
    messages=[
        {
            "role": "system",
            "content": "您是一个有用的AI助手。"
        },
        {
            "role": "user",
            "content": "您好，请介绍一下自己。"
        }
    ],
    temperature=0.6
)

# 获取回复
print(response.choices[0].message.content)