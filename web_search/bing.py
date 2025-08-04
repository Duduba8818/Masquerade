import agentscope
from agentscope.agents import ReActAgent
from agentscope.message import Msg
from agentscope.service import ServiceToolkit, ServiceResponse, ServiceExecStatus, bing_search
import json
import os


from agentscope.service import bing_search, ServiceToolkit







agentscope.init(model_configs="qwen7b.json")


service_toolkit = ServiceToolkit()


service_toolkit.add(bing_search, api_key= '', num_results=5)

# 定义解析搜索结果的函数
def parse_search_results(results):
    parsed_info = []
    for result in results:
        parsed_info.append({
            'title': result['title'],
            'snippet': result['snippet']
        })
    return parsed_info






sys_prompt = r"""你是一个强大的AI助手，能够理解用户查询并执行网络搜索。你的任务是：

1. 分析用户的查询，提取关键信息（主题、日期、地点等）。
2. 如果需要，使用bing_search函数执行网络搜索。
3. 分析搜索结果，提取最相关的信息。
4. 根据原始查询和搜索结果，生成一个直接、信息丰富的回答。

请记住：
- 当涉及到日期时（如"今天"、"明天"），请使用具体的日期（YYYY-MM-DD格式）。
- 始终提供最新、最相关的信息。
- 如果搜索结果不足以回答问题，请说明这一点并建议可能的下一步。

当前日期：[CURRENT_DATE]

重要：你的回复必须是一个JSON格式的字典，包含在Markdown的代码块中，如下所示：

```json
{
    "thought": "你的思考过程",
    "speak": "你要对用户说的话",
    "function": [
        {
            "name": "bing_search",
            "arguments": {
                "question": "搜索查询"
            }
        }
    ]
}
```

如果不需要执行搜索，请将"function"设置为空列表[]。例如：

```json
{
    "thought": "用户的问题可以直接回答，不需要搜索",
    "speak": "这是对用户的回答",
    "function": []
}
```

注意:
1. 在使用工具函数之前，请充分理解它们的功能和参数。
2. 你应该决定是否需要使用工具函数，如果不需要，则在"function"字段中返回一个空列表。
3. 确保你提供给工具函数的参数类型和值是正确的。
4. 不要想当然。例如，你所在的位置、现在的时间等，你可以尝试使用工具函数获取信息。
5. 如果函数执行失败，你应该分析错误并尝试解决它。

请始终以这种JSON格式回复，即使你认为不需要执行搜索。"""





react_agent_config = {
    "name": "BingSearchAssistant",
    "model_config_name": "flask_Qwen-7B-Chat",
    "sys_prompt": sys_prompt,
    "service_toolkit": service_toolkit,
    "max_iters": 5,
    "verbose": True
}


search_assistant = ReActAgent(**react_agent_config)


def chat_with_assistant(query):
    user_message = Msg(name="User", content=query)
    response = search_assistant(user_message)

    if hasattr(response, 'function_calls') and response.function_calls:
        for call in response.function_calls:
            if call['name'] == 'bing_search' and 'result' in call:
                parsed_results = parse_search_results(call['result'])
    
                followup_msg = Msg(name="System", content=f"Here are the parsed search results: {parsed_results}")
                response = search_assistant(followup_msg)
    
    print(f"User: {query}")
    print(f"Assistant: {response.content}\n")


if __name__ == "__main__":
    chat_with_assistant("联网搜索现在英国首相是谁。")