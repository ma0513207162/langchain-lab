"""
顺序链 (Sequential Chain) 示例
演示如何使用 LCEL（LangChain Expression Language）将多个链按顺序连接，
前一个链的输出作为后一个链的输入
"""

import os
from typing import Any
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.runnables import RunnableLambda

# 加载环境变量
load_dotenv()

def main():
    """主函数：演示使用 LCEL 实现顺序链"""
    
    # 初始化 LLM
    llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0.7)
    
    print("=" * 50)
    print("顺序链示例")
    print("=" * 50)
    
    # # 示例1：简单顺序链（使用 LCEL 管道操作符）
    # print("\n【示例1：简单顺序链（LCEL）】")
    # print("任务：生成一个故事大纲，然后将其扩展为详细故事\n")
    
    # # 第一个链：生成故事大纲
    # outline_prompt = PromptTemplate(
    #     input_variables=["topic"],
    #     template="请为以下主题创建一个简短的故事大纲（3-4句话）：{topic}"
    # )
    
    # # 第二个链：扩展故事（需要将第一个链的输出转换为字典格式）
    # story_prompt = PromptTemplate(
    #     input_variables=["outline"],
    #     template="请根据以下大纲扩展成一个完整的故事（200字左右）：\n{outline}"
    # )
    
    # # 定义处理函数：将第一个链的输出转换为第二个链需要的格式
    # def create_outline(inputs):
    #     outline_result = (outline_prompt | llm).invoke(inputs)
    #     return {"outline": outline_result.content}
    
    # # 使用 LCEL 连接：生成大纲 -> 转换为字典 -> 扩展故事
    # simple_chain = (
    #     RunnableLambda(create_outline)
    #     | story_prompt
    #     | llm
    #     | RunnableLambda(lambda x: x.content)
    # )
    
    # result = simple_chain.invoke({"topic": "一个关于时间旅行的科幻故事"})
    # print(f"\n最终故事:\n{result}\n")
    
    # # 示例2：多步骤顺序链（使用 LCEL，保留中间结果）
    # print("\n【示例2：多步骤顺序链（LCEL）】")
    # print("任务：分析产品，生成营销策略，然后创建广告文案\n")
    
    # # 定义各个步骤的提示模板
    # analysis_prompt = PromptTemplate(
    #     input_variables=["product"],
    #     template="请分析以下产品的特点和优势：{product}"
    # )
    
    # strategy_prompt = PromptTemplate(
    #     input_variables=["product", "analysis"],
    #     template="基于以下产品信息和分析，制定营销策略：\n产品：{product}\n分析：{analysis}"
    # )
    
    # ad_prompt = PromptTemplate(
    #     input_variables=["product", "strategy"],
    #     template="根据以下产品和营销策略，创作一段吸引人的广告文案：\n产品：{product}\n策略：{strategy}"
    # )
    
    # # 链1：产品分析
    # def run_analysis(inputs):
    #     result = (analysis_prompt | llm).invoke(inputs)
    #     return {"analysis": result.content, **inputs}
    
    # # 链2：生成营销策略
    # def run_strategy(inputs):
    #     result = (strategy_prompt | llm).invoke(inputs)
    #     return {"strategy": result.content, **inputs}
    
    # # 链3：创建广告文案
    # def run_ad(inputs):
    #     result = (ad_prompt | llm).invoke(inputs)
    #     return {"advertisement": result.content, **inputs}
    
    # # 使用 LCEL 连接所有步骤
    # sequential_chain = (
    #     RunnableLambda(run_analysis)
    #     | RunnableLambda(run_strategy)
    #     | RunnableLambda(run_ad)
    # )
    
    # result = sequential_chain.invoke({"product": "智能家居控制系统"})
    
    # print("\n=== 完整结果 ===")
    # print(f"\n产品分析:\n{result['analysis']}\n")
    # print(f"营销策略:\n{result['strategy']}\n")
    # print(f"广告文案:\n{result['advertisement']}\n")
    
    # 示例3：多步骤处理流程（使用 LCEL）
    print("\n【示例3：多步骤处理流程（LCEL）】")
    print("任务：翻译 -> 总结 -> 提取关键词\n")
    
    # 定义各个步骤的提示模板
    translate_prompt = PromptTemplate(
        input_variables=["text"],
        template="请将以下中文翻译成英文：{text}"
    )
    
    summarize_prompt = PromptTemplate(
        input_variables=["english_text"],
        template="请用一句话总结以下英文文本：{english_text}"
    )
    
    keyword_prompt = PromptTemplate(
        input_variables=["summary"],
        template="请从以下总结中提取3个关键词：{summary}"
    )
    
    # 定义处理函数，保留中间结果
    def run_translate(inputs):
        result = (translate_prompt | llm).invoke(inputs)
        return {"english_text": result.content, **inputs}
    
    def run_summarize(inputs):
        result = (summarize_prompt | llm).invoke(inputs)
        return {"summary": result.content, **inputs}
    
    def run_keywords(inputs):
        result = (keyword_prompt | llm).invoke(inputs)
        return {"keywords": result.content, **inputs}
    
    # 使用 LCEL 连接所有步骤
    process_chain = (
        RunnableLambda[Any, dict](run_translate)
        | RunnableLambda[Any, dict](run_summarize)
        | RunnableLambda[Any, dict](run_keywords)
    )
    
    result = process_chain.invoke({
        "text": "人工智能正在改变我们的生活方式，从智能手机到自动驾驶汽车，AI技术无处不在。"
    })
    
    print("\n=== 处理结果 ===")
    print(f"英文翻译: {result['english_text']}\n")
    print(f"总结: {result['summary']}\n")
    print(f"关键词: {result['keywords']}\n")
    
    print("=" * 50)
    print("示例完成！")
    print("=" * 50)

if __name__ == "__main__":
    main()

