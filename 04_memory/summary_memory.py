"""
摘要记忆 (Summary Memory) 示例
演示如何将对话历史压缩为摘要，节省 token
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_community.memory import ConversationSummaryMemory

from langchain_community.chains import ConversationChain
from langchain_core.prompts import PromptTemplate

# 加载环境变量
load_dotenv()

def main():
    """主函数：演示 ConversationSummaryMemory 的使用"""
    
    # 初始化 LLM（用于生成摘要）
    llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0.7)
    
    print("=" * 50)
    print("摘要记忆示例")
    print("=" * 50)
    
    # 创建摘要记忆
    # 当对话历史超过 max_token_limit 时，会自动生成摘要
    memory = ConversationSummaryMemory(
        llm=llm,
        return_messages=True,
        memory_key="history"
    )
    
    # 创建提示词模板
    template = """你是一位友好的AI助手。
        当前对话摘要：
        {history}
        当前对话：
        {input}
        助手：
    """
            
    prompt = PromptTemplate(
        input_variables=["history", "input"],
        template=template
    )
    
    # 创建对话链
    # verbose=True 参数可以让链在运行时输出详细的调试信息（比如提示词内容、传入和传出数据等），方便观察链的执行过程。如果为 False，则不会显示这些详细日志。
    conversation = ConversationChain(
        llm=llm,
        prompt=prompt,
        memory=memory,
        verbose=True  # 显示详细执行信息，便于调试
    )
    
    # 模拟长对话
    print("\n【长对话示例（会自动生成摘要）】\n")
    questions = [
        "我的名字是王五，我是一名软件工程师，工作5年了。",
        "我主要使用 Python 和 JavaScript 编程。",
        "我最近在学习机器学习。",
        "我的工作地点在北京。",
        "我刚才说我叫什么名字？",
        "我工作几年了？",
        "我在哪里工作？"
    ]
    
    for i, question in enumerate(questions, 1):
        print(f"第 {i} 轮对话:")
        print(f"用户: {question}")
        response = conversation.predict(input=question)
        print(f"助手: {response}\n")
        
        # 显示当前摘要（如果有）
        if hasattr(memory, 'moving_summary_buffer') and memory.moving_summary_buffer:
            print(f"当前摘要: {memory.moving_summary_buffer}\n")
        
    # 查看最终摘要
    print("\n【最终摘要】")
    print(f"摘要内容: {memory.moving_summary_buffer}\n")
    
    # # 示例2：设置最大 token 限制
    # print("\n【示例2：自定义 token 限制】")
    
    # custom_memory = ConversationSummaryMemory(
    #     llm=llm,
    #     max_token_limit=50,  # 设置较小的 token 限制，更容易触发摘要
    #     return_messages=False
    # )
    
    # # 添加一些对话
    # custom_memory.save_context(
    #     {"input": "我喜欢阅读科幻小说"},
    #     {"output": "科幻小说很有趣！"}
    # )
    # custom_memory.save_context(
    #     {"input": "我最喜欢的作者是刘慈欣"},
    #     {"output": "刘慈欣的《三体》很经典！"}
    # )
    
    # print(f"当前缓冲区: {custom_memory.buffer}\n")
    # print(f"当前摘要: {custom_memory.moving_summary_buffer}\n")
    
    print("=" * 50)
    print("示例完成！")
    print("=" * 50)

if __name__ == "__main__":
    main()

