from agentscope.service import bing_search, ServiceToolkit,digest_webpage
import agentscope
from agentscope.agents import ReActAgent


from agentscope.models import PostAPIChatWrapper
#from webtext import extract_webpage 


import time
from agentscope import init
from agentscope.agents import DialogAgent
from agentscope.message import Msg  

# 初始化AgentScope
init(model_configs=r"D:\Study ring\AI\Intel\agentscope\llama31.json")


dialog_agent_config = {
    "name": "WebSearchAssistant",
    "sys_prompt": "You are a very useful assistant.",
    #"model_config_name": "flask_Qwen-7B-Chat",
    "model_config_name":"flask_llama-3.1",
    "use_memory": True,
    "memory_config": {
        "max_turns": 10
    }
}


storyteller_assistant = DialogAgent(**dialog_agent_config)


def chat_with_assistant(query):
  
    user_message = Msg(name="Alice", content=query)
    response = storyteller_assistant.reply(user_message)
    print(f"Human: {query}")
    print(f"Assistant: {response['content']}\n")


if __name__ == "__main__":
    user_question=""


    results = bing_search(question=user_question,
                     api_key="3ffd7e0efa3e46769f6dd227fee6b520",
                     num_results=2,
                     mkt="zh-CN")


    #print(results)
    print("----------------------------------------------------")
    url = results["content"][0]["link"]
    result = extract_webpage (
        web_text_or_url=url,

    )

    user_input=f"请根据我给出的资料判断我给的描述是否正确，如果不对，请输出正确的表达。我的描述是{user_question}我给你的资料是{result}"
    user_input="你好，很高兴认识你。"
    s=time.time()
    chat_with_assistant(user_input)
    e=time.time()
    print("time",e-s)
