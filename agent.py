from agentscope.agents import ReActAgent
import agentscope
from agentscope.message import Msg
from agentscope.agents import DialogAgent
from agentscope.service import ServiceToolkit
import requests

import requests
from agentscope.service import ServiceResponse, ServiceExecStatus

def custom_web_search(query: str, num_results: int = 5) -> ServiceResponse:
    """
    Perform a web search using our custom search API.

    This function sends a search query to a custom search service and returns the results.
    It can be used to find information on various topics from the internet.

    Args:
        query (str): The search query string. This is the text you want to search for.
        num_results (int, optional): Number of search results to return. Defaults to 5.

    Returns:
        ServiceResponse: An object containing the search results or error information.
        If successful, the content will be a list of search result URLs.
    """
    url = "http://127.0.0.1:5000/search"
    try:
        response = requests.post(url, json={"query": query, "num_results": num_results})
        response.raise_for_status()
        results = response.json()['results']
        return ServiceResponse(status=ServiceExecStatus.SUCCESS, content=results)
    except Exception as e:
        return ServiceResponse(status=ServiceExecStatus.ERROR, content=str(e))


agentscope.init(
    model_configs="qwen7b.json"

)



service_toolkit = ServiceToolkit()
service_toolkit.add(
    custom_web_search,
    num_results=5  # 默认返回5个结果
)



custom_web_search_tool = Tool(
    name="custom_web_search",
    description="Perform a web search using our custom search API.",
    func=lambda query, num_results=5: service_toolkit.parse_and_call_func(
        f'[{{"name": "custom_web_search", "arguments": {{"query": "{query}", "num_results": {num_results}}}}}]'
    )
)





react_agent_config = {
    "name": "WebSearchAssistant",
    "model_config_name": "flask_Qwen-7B-Chat",  
    "sys_prompt": "You are an AI assistant that can perform web searches. Use the custom_web_search tool when you need to find information online.",
    "tools": [custom_web_search_tool]
}


search_assistant = ReActAgent(**react_agent_config)


def chat_with_assistant(query):
    user_message = Msg(name="User", content=query)
    response = search_assistant(user_message)
    print(f"User: {query}")
    print(f"Assistant: {response.content}\n")


if __name__ == "__main__":
    chat_with_assistant("告诉我今天上海的天气。")



























# dialog_agent_config = {
#     "name": "ConversationAssistant",
#     "model_config_name": "flask_Qwen-7B-Chat",  # 确保这个配置名在您的 model_configs.json 中存在
#     "sys_prompt": "You are a friendly AI assistant engaged in casual conversation. Respond naturally and engagingly to the user's messages.",
# }

# # 创建 DialogAgent 实例
# conversation_assistant = DialogAgent(**dialog_agent_config)

# # 使用 DialogAgent
# user_message = Msg(name="User", content="2012年，在非洲有一种严重的传染病，叫新冠肺炎。判断这句话是否属实，把这句话改成正确的表达。")
# response = conversation_assistant(user_message)
# #print(response.content)

