"""
Prompt 模板示例
演示如何使用 PromptTemplate 创建可复用的提示词模板
"""

import os
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

# 加载环境变量
load_dotenv()

def main():
    """主函数：演示 PromptTemplate 的使用"""
    
    # 初始化 LLM
    llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0.7)
    
    print("=" * 50)
    print("Prompt 模板示例")
    print("=" * 50)
    
    # 示例1：基础 PromptTemplate
    print("\n【示例1：基础 PromptTemplate】")
    template = PromptTemplate(
        input_variables=["topic", "audience"],  # 定义模板变量
        template="请为{audience}解释什么是{topic}，要求简洁明了，不超过100字。"
    )
    
    # 格式化提示词
    prompt = template.format(topic="区块链", audience="小学生")
    print(f"生成的提示词: {prompt}\n")
    
    # 使用 LCEL 方式（LangChain Expression Language）
    # 这行代码的意思是：将 prompt 模板与大语言模型（llm）组合成一个链，
    # 当你给这个链输入变量时，首先会用这些变量渲染（format）模板，
    # 然后把生成的 prompt 发送给 llm 得到模型回复。
    # 相当于一步完成了“生成提示词”+“调用模型”。
    chain = template | llm
    response = chain.invoke({"topic": "区块链", "audience": "小学生"})
    print(f"LLM 回答: {response.content}\n")
    
    # 示例2：多变量模板
    print("\n【示例2：多变量模板】")
    translation_template = PromptTemplate(
        input_variables=["source_lang", "target_lang", "text"],
        template="请将以下{source_lang}文本翻译成{target_lang}：\n\n{text}"
    )
    
    # 使用 LCEL 方式
    chain = translation_template | llm
    response = chain.invoke({
        "source_lang": "中文",
        "target_lang": "英文",
        "text": "人工智能正在改变我们的世界。"
    })
    print(f"翻译结果: {response.content}\n")
    
    # 示例3：从文件加载模板（字符串形式）
    print("\n【示例3：复杂模板】")
    code_review_template = PromptTemplate(
        input_variables=["code", "language"],
        template="""你是一位经验丰富的{language}代码审查专家。
请审查以下代码，指出潜在的问题和改进建议：

代码：
```{language}
{code}
```

请从以下几个方面进行审查：
1. 代码风格
2. 潜在 bug
3. 性能优化
4. 最佳实践

审查结果："""
    )
    
    # 使用 LCEL 方式
    chain = code_review_template | llm
    sample_code = """
def calculate_sum(numbers):
    total = 0
    for i in range(len(numbers)):
        total = total + numbers[i]
    return total
"""
    response = chain.invoke({"code": sample_code, "language": "Python"})
    print(f"代码审查结果:\n{response.content}\n")
    
    print("=" * 50)
    print("示例完成！")
    print("=" * 50)

if __name__ == "__main__":
    main()

