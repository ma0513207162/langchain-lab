"""
路由链 (Router Chain) 示例
演示如何使用 LCEL（LangChain Expression Language）根据输入内容路由到不同的处理链
"""

import os
import re
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.runnables import RunnableLambda

# 加载环境变量
load_dotenv()

def main():
    """主函数：演示使用 LCEL 实现路由链"""
    
    # 初始化 LLM
    llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0.7)
    
    print("=" * 50)
    print("路由链示例")
    print("=" * 50)
    
    # 定义多个专业领域的提示词模板
    prompt_infos = [
        {
            "name": "编程",
            "description": "适合回答编程、软件开发、算法等技术问题",
            "prompt_template": """你是一位资深的编程专家，擅长解答各种编程问题。
                请用专业但易懂的方式回答以下问题：
                问题：{input}
                回答："""
        },
        {
            "name": "科学",
            "description": "适合回答科学、物理、化学、生物等自然科学问题",
            "prompt_template": """你是一位科学教育专家，擅长用通俗易懂的方式解释科学概念。
                请回答以下科学问题：
                问题：{input}
                回答："""
        },
        {
            "name": "历史",
            "description": "适合回答历史、文化、历史事件等相关问题",
            "prompt_template": """你是一位历史学家，对世界历史有深入的了解。
                请回答以下历史问题：
                问题：{input}
                回答："""
        },
        {
            "name": "通用",
            "description": "适合回答一般性问题或无法分类的问题",
            "prompt_template": """你是一位知识渊博的助手，能够回答各种问题。
                请回答以下问题：

                问题：{input}
                回答："""
        }
    ]
    
    # 创建多个目标链（使用 LCEL）
    destination_chains = {}
    for p_info in prompt_infos:
        name = p_info["name"]
        prompt_template = p_info["prompt_template"]
        chain = PromptTemplate.from_template(prompt_template) | llm | RunnableLambda(lambda x: x.content)
        destination_chains[name] = chain
    
    # 创建默认链（当无法路由时使用）
    default_chain = PromptTemplate.from_template("{input}") | llm | RunnableLambda(lambda x: x.content)
    
    # 创建路由提示词模板
    destinations = [f"{p['name']}: {p['description']}" for p in prompt_infos]
    destinations_str = "\n".join(destinations)
    
    router_template = """给定原始问题，选择最适合回答该问题的专家。
                你可以选择以下专家之一：
                {destinations}
                问题: {{input}}
                请只回答专家的名称，不要添加任何其他内容。"""
                    
    router_prompt = PromptTemplate(
        template=router_template.format(destinations=destinations_str),
        input_variables=["input"]
    )
    
    # 定义路由函数
    def route_question(inputs):
        """根据输入问题路由到相应的链"""
        question = inputs.get("input", inputs) if isinstance(inputs, dict) else inputs
        
        # 使用 LLM 决定路由
        router_chain = router_prompt | llm | RunnableLambda(lambda x: x.content.strip())
        destination_name = router_chain.invoke({"input": question})
        
        # 清理路由结果（移除可能的标点符号）
        destination_name = re.sub(r'[^\w\s]', '', destination_name).strip()
        
        # 匹配目标链
        for name in destination_chains.keys():
            if name in destination_name or destination_name in name:
                print(f"  [路由到: {name}]")
                return destination_chains[name].invoke({"input": question})
        
        # 如果无法匹配，使用默认链
        print(f"  [路由到: 默认]")
        return default_chain.invoke({"input": question})
    
    # 创建路由链
    chain = RunnableLambda(route_question)
    
    # 测试不同的问题
    test_questions = [
        "什么是 Python 的装饰器？",
        "黑洞是如何形成的？",
        "第一次世界大战的起因是什么？",
        "今天天气怎么样？"
    ]
    
    print("\n【路由链测试】\n")
    for question in test_questions:
        print(f"问题: {question}")
        print("-" * 50)
        try:
            result = chain.invoke({"input": question})
            print(f"回答: {result}\n")
        except Exception as e:
            print(f"错误: {e}\n")
    
    # # 示例2：简单的条件路由（手动实现，使用 LCEL）
    # print("\n【示例2：简单条件路由（LCEL）】")
    
    # # 使用 LCEL 创建链
    # programming_chain = PromptTemplate(
    #     input_variables=["question"],
    #     template="作为编程专家，请回答：{question}"
    # ) | llm | RunnableLambda(lambda x: x.content)
    
    # # 通用 LCEL 链
    # general_chain = PromptTemplate(
    #     input_variables=["question"],
    #     template="请回答：{question}"
    # ) | llm | RunnableLambda(lambda x: x.content)
    
    # def route_question_simple(inputs):
    #     """简单的路由函数（基于关键词）"""
    #     question = inputs.get("question", inputs) if isinstance(inputs, dict) else inputs
    #     programming_keywords = ["代码", "编程", "算法", "函数", "变量", "Python", "Java", "程序"]
        
    #     if any(keyword in question for keyword in programming_keywords):
    #         print(f"  [路由到: 编程专家]")
    #         return programming_chain.invoke({"question": question})
    #     else:
    #         print(f"  [路由到: 通用助手]")
    #         return general_chain.invoke({"question": question})
    
    # # 创建路由链
    # simple_router = RunnableLambda(route_question_simple)
    
    # test_questions_simple = [
    #     "如何写一个 Python 函数？",
    #     "什么是机器学习？",
    #     "如何优化代码性能？"
    # ]
    
    # for question in test_questions_simple:
    #     print(f"\n问题: {question}")
    #     print("-" * 50)
    #     answer = simple_router.invoke({"question": question})
    #     print(f"回答: {answer}")
    
    print("\n" + "=" * 50)
    print("示例完成！")
    print("=" * 50)

if __name__ == "__main__":
    main()

