"""
自定义工具 Agent 示例
演示如何创建自定义工具并构建更复杂的 Agent
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.agents import initialize_agent, AgentType, Tool
from langchain.agents import AgentExecutor
from langchain_core.prompts import PromptTemplate
from langchain_community.memory import ConversationBufferMemory
from typing import Optional
import requests


# 加载环境变量
load_dotenv()

def search_wikipedia(query: str) -> str:
    """Wikipedia 搜索工具（简化版）"""
    try:
        # 这里使用 Wikipedia API 的简化示例
        # 实际使用时需要安装 wikipedia 库或使用 API
        url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{query}"
        response = requests.get(url, timeout=5)
        if response.status_code == 200:
            data = response.json()
            return data.get('extract', '未找到相关信息')
        return "未找到相关信息"
    except Exception as e:
        return f"搜索错误: {e}"

def get_current_time() -> str:
    """获取当前时间工具"""
    from datetime import datetime
    return f"当前时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"

def text_analyzer(text: str) -> str:
    """文本分析工具"""
    word_count = len(text.split())
    char_count = len(text)
    char_count_no_space = len(text.replace(" ", ""))
    
    return f"""
    文本分析结果：
    - 单词数: {word_count}
    - 字符数（含空格）: {char_count}
    - 字符数（不含空格）: {char_count_no_space}
    """

def file_operations(operation: str, filename: str, content: Optional[str] = None) -> str:
    """文件操作工具"""
    try:
        if operation == "read":
            if os.path.exists(filename):
                with open(filename, "r", encoding="utf-8") as f:
                    return f.read()
            return f"文件 {filename} 不存在"
        elif operation == "write" and content:
            with open(filename, "w", encoding="utf-8") as f:
                f.write(content)
            return f"成功写入文件 {filename}"
        else:
            return "不支持的操作"
    except Exception as e:
        return f"文件操作错误: {e}"

def main():
    """主函数：演示自定义工具 Agent"""
    
    # 初始化 LLM
    llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0)
    
    print("=" * 50)
    print("自定义工具 Agent 示例")
    print("=" * 50)
    
    # 创建自定义工具
    tools = [
        Tool(
            name="Wikipedia搜索",
            func=search_wikipedia,
            description="用于搜索 Wikipedia 上的信息。输入应该是搜索关键词，如'Python'、'人工智能'。"
        ),
        Tool(
            name="当前时间",
            func=lambda x: get_current_time(),
            description="用于获取当前日期和时间。输入可以是任意内容，工具会返回当前时间。"
        ),
        Tool(
            name="文本分析",
            func=text_analyzer,
            description="用于分析文本的统计信息，包括单词数、字符数等。输入应该是要分析的文本。"
        ),
        Tool(
            name="文件操作",
            func=lambda x: file_operations("read", x) if os.path.exists(x) else "文件不存在",
            description="用于读取文件内容。输入应该是文件路径。"
        ),
    ]
    
    # 创建带记忆的 Agent
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True
    )
    
    # 初始化 Agent
    agent = initialize_agent(
        tools=tools,
        llm=llm,
        agent=AgentType.CONVERSATIONAL_REACT_DESCRIPTION,  # 支持对话
        memory=memory,
        verbose=True,
        handle_parsing_errors=True
    )
    
    # 测试 Agent
    print("\n【测试自定义工具 Agent】\n")
    
    test_questions = [
        "现在几点了？",
        "帮我分析一下这段文本：'LangChain 是一个强大的框架，用于构建 LLM 应用。'",
        "搜索一下 Python 编程语言的信息",
        "读取 test_document.txt 文件的内容（如果存在）"
    ]
    
    for i, question in enumerate(test_questions, 1):
        print(f"问题 {i}: {question}")
        print("-" * 50)
        try:
            result = agent.run(input=question)
            print(f"\n最终答案: {result}\n")
        except Exception as e:
            print(f"错误: {e}\n")
        print("=" * 50 + "\n")
    
    # 示例2：创建更复杂的工具
    print("\n【示例2：复杂工具示例】")
    
    def advanced_calculator(expression: str) -> str:
        """高级计算器工具"""
        try:
            # 安全的数学计算
            import math
            # 允许使用常见的数学函数
            allowed_names = {
                k: v for k, v in math.__dict__.items() if not k.startswith("__")
            }
            allowed_names.update({"abs": abs, "round": round, "min": min, "max": max})
            result = eval(expression, {"__builtins__": {}}, allowed_names)
            return f"计算结果: {result}"
        except Exception as e:
            return f"计算错误: {e}"
    
    def unit_converter(value: str, from_unit: str, to_unit: str) -> str:
        """单位转换工具"""
        conversions = {
            ("米", "英尺"): lambda x: x * 3.28084,
            ("英尺", "米"): lambda x: x / 3.28084,
            ("千克", "磅"): lambda x: x * 2.20462,
            ("磅", "千克"): lambda x: x / 2.20462,
            ("摄氏度", "华氏度"): lambda x: (x * 9/5) + 32,
            ("华氏度", "摄氏度"): lambda x: (x - 32) * 5/9,
        }
        
        key = (from_unit, to_unit)
        if key in conversions:
            try:
                result = conversions[key](float(value))
                return f"{value} {from_unit} = {result:.2f} {to_unit}"
            except ValueError:
                return "数值格式错误"
        return f"不支持从 {from_unit} 转换到 {to_unit}"
    
    advanced_tools = [
        Tool(
            name="高级计算器",
            func=advanced_calculator,
            description="用于执行数学计算，支持基本运算和数学函数（sin, cos, sqrt 等）。"
        ),
        Tool(
            name="单位转换",
            func=lambda x: unit_converter(*x.split()) if len(x.split()) == 3 else "格式：数值 原单位 目标单位",
            description="用于单位转换，支持长度、重量、温度等单位。输入格式：数值 原单位 目标单位，如'100 米 英尺'。"
        ),
    ]
    
    advanced_agent = initialize_agent(
        tools=advanced_tools,
        llm=llm,
        agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
        verbose=True
    )
    
    advanced_questions = [
        "计算 sin(30) + cos(60)",
        "将 100 米转换成英尺",
        "将 25 摄氏度转换成华氏度"
    ]
    
    for question in advanced_questions:
        print(f"\n问题: {question}")
        print("-" * 50)
        try:
            result = advanced_agent.run(question)
            print(f"\n结果: {result}\n")
        except Exception as e:
            print(f"错误: {e}\n")
    
    # 工具开发建议
    print("\n【工具开发建议】")
    print("""
    1. 工具函数应该：
       - 有清晰的输入输出
       - 包含错误处理
       - 返回字符串格式的结果
    
    2. 工具描述应该：
       - 准确描述工具功能
       - 说明输入格式
       - 给出使用示例
    
    3. 工具选择：
       - 使用合适的工具数量（通常 3-10 个）
       - 避免功能重复的工具
       - 确保工具描述清晰
    
    4. Agent 配置：
       - 选择合适的 Agent 类型
       - 根据场景决定是否需要 Memory
       - 设置合适的 verbose 级别用于调试
    """)
    
    print("=" * 50)
    print("示例完成！")
    print("=" * 50)

if __name__ == "__main__":
    main()

