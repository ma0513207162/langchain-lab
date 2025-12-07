"""
Anthropic Claude 模型示例
演示如何使用 LangChain 连接 Anthropic 的 Claude 模型
"""

import os
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage

# 加载环境变量
load_dotenv()

def main():
    """主函数：演示 Anthropic Claude 模型的基本使用"""
    
    # 初始化 Anthropic Claude 模型
    # model 可以是 "claude-3-opus-20240229", "claude-3-sonnet-20240229" 等
    llm = ChatAnthropic(
        model="claude-3-sonnet-20240229",
        temperature=0.7,
        max_tokens=500,
    )
    
    print("=" * 50)
    print("Anthropic Claude 模型示例")
    print("=" * 50)
    
    # 基本调用
    print("\n【基本调用】")
    response = llm.invoke("请用一句话解释什么是机器学习？")
    print(f"回答: {response.content}")
    
    # 使用系统消息
    print("\n【使用系统消息】")
    messages = [
        SystemMessage(content="你是一位友好的编程导师，喜欢用比喻来解释概念。"),
        HumanMessage(content="请用比喻解释什么是递归？")
    ]
    response = llm.invoke(messages)
    print(f"回答: {response.content}")
    
    print("\n" + "=" * 50)
    print("示例完成！")
    print("=" * 50)

if __name__ == "__main__":
    # 检查 API Keyd
    if not os.getenv("ANTHROPIC_API_KEY"):
        print("警告: 未找到 ANTHROPIC_API_KEY，请先在 .env 文件中配置")
    else:
        main()

