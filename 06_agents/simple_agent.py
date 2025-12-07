"""
简单 Agent 示例
演示如何创建一个能够使用工具的 Agent
"""

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_community.agents import create_react_agent, AgentExecutor
from langchain_core.tools import Tool
from langchain import hub
from langchain_community.utilities import PythonREPL

# 加载环境变量
load_dotenv()

def get_weather(city: str) -> str:
    """模拟天气查询工具"""
    # 这里只是示例，实际应该调用真实的天气 API
    weather_data = {
        "北京": "晴天，温度 25°C",
        "上海": "多云，温度 22°C",
        "广州": "小雨，温度 28°C",
    }
    return weather_data.get(city, f"{city}的天气信息暂不可用")

def calculate(expression: str) -> str:
    """计算器工具"""
    try:
        result = eval(expression)
        return f"计算结果: {result}"
    except Exception as e:
        return f"计算错误: {e}"

def main():
    """主函数：演示简单 Agent 的使用"""
    
    # 初始化 LLM
    llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0)
    
    print("=" * 50)
    print("简单 Agent 示例")
    print("=" * 50)
    
    # 定义工具
    tools = [
        Tool(
            name="天气查询",
            func=lambda city: get_weather(city),
            description="用于查询指定城市的天气信息。输入应该是城市名称，如'北京'、'上海'。"
        ),
        Tool(
            name="计算器",
            func=lambda expr: calculate(expr),
            description="用于执行数学计算。输入应该是数学表达式，如'2+2'、'10*5'。"
        ),
    ]
    
    # 获取 ReAct prompt
    prompt = hub.pull("hwchase17/react")
    
    # 创建 ReAct Agent
    agent = create_react_agent(llm, tools, prompt, verbose=True)
    
    # 创建 Agent Executor
    agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,  # 显示详细过程
        handle_parsing_errors=True  # 处理解析错误
    )
    
    # 测试 Agent
    print("\n【测试 Agent】\n")
    
    test_questions = [
        "北京今天天气怎么样？",
        "帮我计算 123 * 456 等于多少？",
        "先查询上海的天气，然后计算 100 除以 4 的结果。"
    ]
    
    for i, question in enumerate(test_questions, 1):
        print(f"问题 {i}: {question}")
        print("-" * 50)
        try:
            result = agent_executor.invoke({"input": question})
            print(f"\n最终答案: {result['output']}\n")
        except Exception as e:
            print(f"错误: {e}\n")
        print("=" * 50 + "\n")
    
    # 示例2：使用 Python REPL 工具
    print("\n【示例2：使用 Python REPL 工具】")

    python_tools = [
        Tool(
            name="Python REPL",
            func=PythonREPL().run,
            description="用于执行 Python 代码。输入应该是有效的 Python 代码。"
        ),
    ]
    
    # 创建 Python REPL Agent
    python_agent = create_react_agent(llm, python_tools, prompt)
    python_agent_executor = AgentExecutor(
        agent=python_agent,
        tools=python_tools,
        verbose=True
    )
    
    python_questions = [
        "使用 Python 计算 1 到 100 的和",
        "生成一个包含 5 个随机数的列表"
    ]
    
    for question in python_questions:
        print(f"\n问题: {question}")
        print("-" * 50)
        try:
            result = python_agent_executor.invoke({"input": question})
            print(f"\n结果: {result['output']}\n")
        except Exception as e:
            print(f"错误: {e}\n")
    
    # Agent 类型说明
    print("\n【Agent 类型说明】")
    print("""
        LangChain 支持多种 Agent 类型：
        
        1. ZERO_SHOT_REACT_DESCRIPTION:
        - 使用 ReAct 框架
        - 不需要示例
        - 适合大多数场景
        
        2. REACT_DOCSTORE:
        - 用于文档存储查询
        - 需要文档存储工具
        
        3. SELF_ASK_WITH_SEARCH:
        - 自问自答模式
        - 需要搜索工具
        
        4. CONVERSATIONAL_REACT_DESCRIPTION:
        - 支持对话历史
        - 需要 Memory
        
        5. CHAT_ZERO_SHOT_REACT_DESCRIPTION:
        - 聊天格式的 ReAct
        - 适合对话场景
    """)
    
    print("=" * 50)
    print("示例完成！")
    print("=" * 50)

if __name__ == "__main__":
    main()

