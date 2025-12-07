"""
窗口记忆 (Window Memory) 示例
演示如何只保留最近 N 轮对话
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_community.memory import ConversationBufferWindowMemory
from langchain_community.chains import ConversationChain
from langchain_core.prompts import PromptTemplate

# 加载环境变量
load_dotenv()

def main():
    """主函数：演示 ConversationBufferWindowMemory 的使用"""
    
    # 初始化 LLM
    llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0.7)
    
    print("=" * 50)
    print("窗口记忆示例")
    print("=" * 50)
    
    # 创建窗口记忆（只保留最近 k 轮对话）
    memory = ConversationBufferWindowMemory(
        k=3,  # 只保留最近 3 轮对话
        return_messages=True
    )
    
    # 创建提示词模板
    template = """你是一位友好的AI助手。

        最近几轮对话：
        {history}

        当前对话：
        {input}
        助手："""
    
    prompt = PromptTemplate(
        input_variables=["history", "input"],
        template=template
    )
    
    # 创建对话链
    conversation = ConversationChain(
        llm=llm,
        prompt=prompt,
        memory=memory,
        verbose=True
    )
    
    # 模拟多轮对话
    print("\n【多轮对话示例（只保留最近3轮）】\n")
    
    questions = [
        "我的名字是赵六",
        "我是一名设计师",
        "我工作3年了",
        "我住在上海",
        "我擅长 UI 设计",
        "我刚才说我叫什么名字？",  # 这个问题可能无法回答，因为名字在窗口外
        "我住在哪里？"  # 这个问题可以回答，因为"住在上海"在窗口内
    ]
    
    for i, question in enumerate(questions, 1):
        print(f"第 {i} 轮对话:")
        print(f"用户: {question}")
        response = conversation.predict(input=question)
        print(f"助手: {response}\n")
        
        # 显示当前记忆窗口
        if hasattr(memory, 'chat_memory'):
            messages = memory.chat_memory.messages
            print(f"当前窗口中的对话数: {len(messages) // 2}\n")
    
    # 查看当前窗口内容
    print("\n【当前窗口内容】")
    print(f"窗口内容: {memory.buffer}\n")
    
    # 示例2：不同窗口大小的对比
    print("\n【示例2：不同窗口大小对比】")
    
    # 小窗口（k=1）
    small_memory = ConversationBufferWindowMemory(k=1)
    small_memory.save_context({"input": "第一句话"}, {"output": "回复1"})
    small_memory.save_context({"input": "第二句话"}, {"output": "回复2"})
    small_memory.save_context({"input": "第三句话"}, {"output": "回复3"})
    
    print(f"小窗口 (k=1) 内容: {small_memory.buffer}\n")
    
    # 大窗口（k=5）
    large_memory = ConversationBufferWindowMemory(k=5)
    for i in range(1, 6):
        large_memory.save_context(
            {"input": f"第{i}句话"},
            {"output": f"回复{i}"}
        )
    
    print(f"大窗口 (k=5) 内容: {large_memory.buffer}\n")
    
    # 示例3：窗口记忆 vs 完整记忆
    print("\n【示例3：窗口记忆的优势】")
    print("窗口记忆的优势：")
    print("1. 节省 token，降低 API 调用成本")
    print("2. 避免上下文过长导致的性能问题")
    print("3. 只关注最近的对话，更符合实际场景")
    print("\n窗口记忆的劣势：")
    print("1. 会丢失较早的对话信息")
    print("2. 不适合需要长期记忆的场景")
    
    print("\n" + "=" * 50)
    print("示例完成！")
    print("=" * 50)

if __name__ == "__main__":
    main()

