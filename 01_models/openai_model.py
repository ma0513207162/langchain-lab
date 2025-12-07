"""
OpenAI 模型示例
演示如何使用 LangChain 连接 OpenAI 的 GPT 模型
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage


# 加载环境变量
load_dotenv()

# 处理旧版本 langchain-openai 的代理参数问题
# 如果遇到 'proxies' 参数错误，可以尝试更新 langchain-openai 到最新版本
def create_llm(**kwargs):
    """创建 LLM 实例的辅助函数，处理可能的代理问题"""
    try:
        return ChatOpenAI(**kwargs)
    except (TypeError, ValueError) as e:
        # 如果是代理参数问题，临时移除相关环境变量
        if 'proxies' in str(e) or 'unexpected keyword' in str(e):
            # 保存原始环境变量
            env_backup = {}
            proxy_vars = ['HTTP_PROXY', 'HTTPS_PROXY', 'http_proxy', 'https_proxy']
            for var in proxy_vars:
                if var in os.environ:
                    env_backup[var] = os.environ.pop(var)
            
            try:
                llm = ChatOpenAI(**kwargs)
                # 恢复环境变量
                for var, value in env_backup.items():
                    os.environ[var] = value
                return llm
            except Exception:
                # 恢复环境变量
                for var, value in env_backup.items():
                    os.environ[var] = value
                raise
        raise

def basic_invoke():
    """基本调用示例"""
    llm = create_llm(model_name="gpt-3.5-turbo", temperature=0.7)
    response = llm.invoke("请用一句话解释什么是人工智能？")
    print(f"回答: {response.content}\n")


def system_message_example():
    """使用系统消息的示例"""
    llm = create_llm(model_name="gpt-3.5-turbo", temperature=0.7)
    messages = [
        SystemMessage(content="你是一位专业的技术顾问，擅长用简洁的语言解释技术概念。"),
        HumanMessage(content="请解释什么是 LangChain？")
    ]
    response = llm.invoke(messages)
    print(f"回答: {response.content}\n")

def streaming_example():
    """流式输出示例"""
    llm = create_llm(model_name="gpt-3.5-turbo", temperature=0.7)
    print("回答: ", end="", flush=True)
    for chunk in llm.stream("请用三个词描述 Python 编程语言："):
        print(chunk.content, end="", flush=True)
    print("\n")

def conversation_example():
    """
    SystemMessage、HumanMessage、AIMessage 这三个对象的区别说明示例

    - SystemMessage：系统消息，通常用于设定 AI 的角色或全局行为，比如『你是一个友好的助手』等系统指令，模型在对话开始时“读到”这些设定。
    - HumanMessage：人类（用户）消息，代表真实用户输入的内容，如提问、对话等。
    - AIMessage：AI 回复消息，表示模型生成的回复内容，用于在多轮对话中累积 AI 的历史回答。

    下面通过一个简单多轮对话演示这三类消息如何协同工作：
    """
    from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

    llm = create_llm(model_name="gpt-3.5-turbo", temperature=0.7)
    conversation = [
        SystemMessage(content="你是一个友好的助手。"),  # 设定系统角色
        HumanMessage(content="你好，我的名字是张三。"),   # 用户的第一个输入
    ]

    print("消息队列初始化：")
    for msg in conversation:
        print(f"{msg.__class__.__name__}: {msg.content}")

    # AI 首次回复
    response = llm.invoke(conversation)
    print(f"AIMessage: {response.content}")

    # 对话队列添加 AIMessage（模型的回答）以保持完整对话历史
    conversation.append(AIMessage(content=response.content))

    # 用户继续下一轮提问
    conversation.append(HumanMessage(content="请记住我的名字，然后告诉我今天天气怎么样？"))

    print("\n新一轮消息队列：")
    for msg in conversation:
        print(f"{msg.__class__.__name__}: {msg.content}")

    # 再次调用模型
    response = llm.invoke(conversation)
    print(f"AIMessage: {response.content}\n")

    print("\n总结：\nSystemMessage 用于设定 AI 角色/指令，HumanMessage 代表用户输入，AIMessage 表示 AI（模型）的回复。对话时要交替使用这些对象来维持 AI 对话的上下文。")

def batch_processing():
    """批量处理示例"""
    llm = create_llm(model_name="gpt-3.5-turbo", temperature=0.7, max_tokens=100)
    questions = [
        "什么是机器学习？",
        "什么是深度学习？",
        "什么是神经网络？"
    ]
    
    print("批量处理问题：")
    for question in questions:
        response = llm.invoke(question)
        print(f"Q: {question}")
        print(f"A: {response.content}\n")

def temperature_comparison():
    """不同 temperature 设置对比"""
    questions = "用一句话解释什么是量子计算？"
    
    print("Temperature 对比：")
    for temp in [0.0, 0.7, 1.0]:
        llm = create_llm(model_name="gpt-3.5-turbo", temperature=temp, max_tokens=100)
        response = llm.invoke(questions)
        print(f"Temperature {temp}: {response.content}")


def get_usage_info(response):
    """获取 token 使用信息"""
    if hasattr(response, 'response_metadata'):
        usage = response.response_metadata.get('token_usage', {})
        if usage:
            print(f"Token 使用情况: {usage}")

def main():
    """主函数：演示 OpenAI 模型的各种使用方式"""
    
    print("=== OpenAI 模型示例 ===\n")
    
    # print("1. 基本调用")
    # basic_invoke()
    
    # print("2. 系统消息")
    # system_message_example()
    
    # print("3. 流式输出")
    # streaming_example()
    
    # print("4. 多轮对话")
    # conversation_example()
    
    # print("5. 批量处理")
    # batch_processing()
    
    print("6. Temperature 对比")
    temperature_comparison()


# 主函数 
if __name__ == "__main__":
    main()

