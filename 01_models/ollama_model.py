"""
Ollama 本地模型示例
演示如何使用 LangChain 连接本地 Ollama 模型
需要先安装并启动 Ollama: https://ollama.ai/
"""

import os
from dotenv import load_dotenv
from langchain_community.llms import Ollama

# 加载环境变量
load_dotenv()

def main():
    """主函数：演示 Ollama 本地模型的基本使用"""
    
    # 初始化 Ollama 模型
    # model 可以是 "llama2", "mistral", "codellama" 等（需要先在本地安装）
    # base_url 默认为 http://localhost:11434
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    
    llm = Ollama(
        model="llama2",  # 根据你安装的模型修改
        base_url=base_url,
        temperature=0.7,
    )
    
    print("=" * 50)
    print("Ollama 本地模型示例")
    print("=" * 50)
    
    # 基本调用
    print("\n【基本调用】")
    try:
        response = llm.invoke("请用一句话解释什么是深度学习？")
        print(f"回答: {response}")
    except Exception as e:
        print(f"错误: {e}")
        print("\n提示: 请确保：")
        print("1. Ollama 已安装并运行")
        print("2. 已下载模型（例如: ollama pull llama2）")
        print("3. base_url 配置正确")
        return
    
    # 流式输出
    print("\n【流式输出】")
    print("回答: ", end="", flush=True)
    try:
        for chunk in llm.stream("请列出三个常见的编程语言："):
            print(chunk, end="", flush=True)
        print()  # 换行
    except Exception as e:
        print(f"\n错误: {e}")
    
    print("\n" + "=" * 50)
    print("示例完成！")
    print("=" * 50)

if __name__ == "__main__":
    main()

