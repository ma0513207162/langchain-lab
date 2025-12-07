"""
基础 LLM Chain 示例
演示如何使用 LCEL（LangChain Expression Language）将 Prompt 和 LLM 组合
"""

from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

# 加载环境变量
load_dotenv()

def main():
    """主函数：演示 LCEL Chain 的基本使用"""
    
    # 初始化 LLM
    llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0.7)
    
    print("=" * 50)
    print("基础 LLM Chain 示例")
    print("=" * 50)
    
    # 示例1：简单的 LCEL Chain
    print("\n【示例1：简单的 LCEL Chain】")
    prompt = PromptTemplate(
        input_variables=["product"],
        template="为以下产品写一段吸引人的广告文案：{product}"
    )
    
    # 使用 LCEL 方式（LangChain Expression Language）
    chain = prompt | llm
    response = chain.invoke({"product": "智能手表"})
    print(f"广告文案: {response.content}\n")
    
    # 示例2：使用 invoke 方法（单个输入）
    print("\n【示例2：使用 invoke 方法】")
    # 使用 LCEL 方式
    chain = PromptTemplate(
        input_variables=["question"],
        template="请简洁回答：{question}"
    ) | llm
    response = chain.invoke({"question": "什么是 API？"})
    print(f"回答: {response.content}\n")
    
    # 示例3：使用 invoke 方法（多变量输入）
    print("\n【示例3：使用 invoke 方法（多变量）】")
    # 使用 LCEL 方式
    chain = PromptTemplate(
        input_variables=["topic", "style"],
        template="请用{style}的风格介绍{topic}。"
    ) | llm
    result = chain.invoke({"topic": "量子计算", "style": "通俗易懂"})
    print(f"介绍: {result.content}\n")
    
    # 示例4：批量处理
    print("\n【示例4：批量处理】")
    # 使用 LCEL 方式
    chain = PromptTemplate(
        input_variables=["word"],
        template="请解释词语'{word}'的含义，不超过20字。"
    ) | llm
    
    words = ["算法", "递归", "哈希"]
    
    print("批量解释结果:")
    for word in words:
        result = chain.invoke({"word": word})
        print(f"  {word}: {result.content}")
    
    print("\n" + "=" * 50)
    print("示例完成！")
    print("=" * 50)

if __name__ == "__main__":
    main()

