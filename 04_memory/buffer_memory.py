"""
缓冲区记忆 (Buffer Memory) 示例
演示如何保存完整的对话历史
"""
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_community.memory import ConversationBufferMemory
from langchain_community.chains import ConversationChain
from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
)

# 加载环境变量
load_dotenv()

def main():
    """主函数：演示 ConversationBufferMemory 的使用"""
    
    # 初始化 LLM
    llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0.7)
    
    print("=" * 50)
    print("缓冲区记忆示例")
    print("=" * 50)
    
    # 创建缓冲区记忆
    memory = ConversationBufferMemory(
        return_messages=True,  # 返回消息对象而不是字符串
        memory_key="history"   # 记忆的键名
    )
    
    # 创建提示词模板
    prompt = ChatPromptTemplate.from_messages([
        SystemMessagePromptTemplate.from_template(
            "你是一位友好的AI助手，能够记住对话历史。"
        ),
        MessagesPlaceholder(variable_name="history"),  # 插入历史消息
        HumanMessagePromptTemplate.from_template("{input}")
    ])
    
    # 创建对话链
    conversation = ConversationChain(
        llm=llm,
        prompt=prompt,
        memory=memory,
        verbose=True
    )
    
    # 模拟多轮对话
    print("\n【多轮对话示例】\n")
    
    questions = [
        "我的名字是张三，我喜欢编程。",
        "我刚才说我叫什么名字？",
        "我的爱好是什么？",
        "请用一句话总结一下我。"
    ]
    
    for i, question in enumerate(questions, 1):
        print(f"第 {i} 轮对话:")
        print(f"用户: {question}")
        response = conversation.predict(input=question)
        print(f"助手: {response}\n")
    
    # 查看记忆内容
    print("\n【当前记忆内容】")
    print(f"历史记录: {memory.buffer}\n")
    
    # 示例2：手动管理记忆
    # print("\n【示例2：手动管理记忆】")
    
    # manual_memory = ConversationBufferMemory()
    
    # # 手动保存对话
    # manual_memory.save_context(
    #     {"input": "你好，我是李四"},
    #     {"output": "你好李四！很高兴认识你。"}
    # )
    # manual_memory.save_context(
    #     {"input": "我是一名教师"},
    #     {"output": "教师是很伟大的职业！"}
    # )
    
    # # 查看记忆
    # print(f"记忆内容:\n{manual_memory.buffer}\n")
    
    # # 清除记忆
    # manual_memory.clear()
    # print("记忆已清除")
    # print(f"清除后记忆: {manual_memory.buffer}\n")
    
    print("=" * 50)
    print("示例完成！")
    print("=" * 50)

if __name__ == "__main__":
    main()

