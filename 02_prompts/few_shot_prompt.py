"""
少样本学习 (Few-Shot Learning) Prompt 示例
演示如何使用 FewShotPromptTemplate 通过示例引导模型行为
"""
from dotenv import load_dotenv
from langchain_core.prompts import (
    PromptTemplate,
    FewShotPromptTemplate,
    FewShotChatMessagePromptTemplate,
    ChatPromptTemplate,
)
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

# 加载环境变量
load_dotenv()

def main():
    """主函数：演示 FewShotPromptTemplate 的使用"""
    
    # 初始化 LLM
    llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0.7)
    
    print("=" * 50)
    print("少样本学习 Prompt 示例")
    print("=" * 50)
    
    # # 示例1：情感分析 Few-Shot 示例
    # print("\n【示例1：情感分析 Few-Shot】")
    
    # # 定义示例
    # examples = [
    #     {"input": "这部电影太棒了！", "output": "正面"},
    #     {"input": "服务态度很差。", "output": "负面"},
    #     {"input": "今天天气不错。", "output": "中性"},
    # ]
    
    # # 定义示例模板
    # example_template = """
    #     输入: {input}
    #     输出: {output}
    # """
    
    # example_prompt = PromptTemplate(
    #     input_variables=["input", "output"],
    #     template=example_template
    # )
    
    # # 创建 FewShotPromptTemplate
    # few_shot_prompt = FewShotPromptTemplate(
    #     examples=examples,
    #     example_prompt=example_prompt,
    #     prefix="你是一个情感分析专家。根据以下示例，分析输入文本的情感倾向。",
    #     suffix="输入: {input}\n输出:",
    #     input_variables=["input"],
    #     example_separator="\n"
    # )
    
    # # 测试
    # test_input = "这个产品性价比很高，推荐购买！"
    # formatted_prompt = few_shot_prompt.format(input=test_input)
    # print(f"生成的提示词:\n{formatted_prompt}\n")
    
    # # 使用 LCEL 方式（LangChain Expression Language）
    # chain = few_shot_prompt | llm
    # response = chain.invoke({"input": test_input})
    # print(f"分析结果: {response.content}\n")
    
    # # 示例2：代码生成 Few-Shot 示例
    # print("\n【示例2：代码生成 Few-Shot】")
    
    code_examples = [
        {
            "task": "计算列表的平均值",
            "code": "def average(numbers):\n    return sum(numbers) / len(numbers)"
        },
        {
            "task": "检查字符串是否为回文",
            "code": "def is_palindrome(s):\n    return s == s[::-1]"
        },
    ]
    
    code_example_template = """
        任务: {task}
        代码: {code}
    """
    
    code_example_prompt = PromptTemplate(
        input_variables=["task", "code"],
        template=code_example_template
    )
    
    code_few_shot_prompt = FewShotPromptTemplate(
        examples=code_examples,
        example_prompt=code_example_prompt,
        prefix="你是一位 Python 编程专家。根据以下示例，为给定的任务生成 Python 代码。",
        suffix="任务: {task}\n代码:",
        input_variables=["task"],
        example_separator="\n---\n"
    )
    
    test_task = "反转一个列表"
    formatted_prompt = code_few_shot_prompt.format(task=test_task)
    print(f"生成的提示词:\n{formatted_prompt}\n")
    
    # 使用 LCEL 方式
    chain = code_few_shot_prompt | llm
    response = chain.invoke({"task": test_task})
    print(f"生成的代码:\n{response.content}\n")
    
    # 示例3：使用 ChatMessagePromptTemplate（适用于聊天模型）
    print("\n【示例3：聊天格式的 Few-Shot】")
    
    chat_examples = [
        {
            "input": "什么是 Python？",
            "output": "Python 是一种高级编程语言，以简洁和可读性著称。"
        },
        {
            "input": "什么是机器学习？",
            "output": "机器学习是人工智能的一个分支，让计算机从数据中学习。"
        },
    ]
    
    # 为聊天模型创建示例
    # FewShotChatMessagePromptTemplate 需要使用 ChatPromptTemplate 作为 example_prompt
    example_prompt = ChatPromptTemplate.from_messages([
        ("human", "{input}"),
        ("ai", "{output}"),
    ])
    
    few_shot_prompt = FewShotChatMessagePromptTemplate(
        examples=chat_examples,
        example_prompt=example_prompt,
    )
    
    # 将 few-shot 提示集成到最终的聊天提示模板中
    final_prompt = ChatPromptTemplate.from_messages([
        ("system", "你是一位知识渊博的AI助手。根据以下示例回答问题。"),
        few_shot_prompt,
        ("human", "{input}"),
    ])
    
    # 格式化并显示提示词
    formatted_messages = final_prompt.format_messages(input="什么是深度学习？")
    print("聊天格式提示词:")
    for msg in formatted_messages:
        print(f"  {msg.type}: {msg.content}")
    print()
    
    # 使用聊天模型
    response = llm.invoke(formatted_messages)
    print(f"模型回答: {response.content}\n")
    
    print("=" * 50)
    print("示例完成！")
    print("=" * 50)

if __name__ == "__main__":
    main()