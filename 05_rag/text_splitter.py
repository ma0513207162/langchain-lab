"""
文本分割器示例
演示如何将长文档分割成小块，便于向量化和检索
"""

import os
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_text_splitters import CharacterTextSplitter
from langchain_text_splitters import TokenTextSplitter

# 加载环境变量
load_dotenv()

def main():
    """主函数：演示各种文本分割器的使用"""
    
    print("=" * 50)
    print("文本分割器示例")
    print("=" * 50)
    
    # 准备示例文本
    sample_text = """
    LangChain 是一个强大的框架，用于构建基于大语言模型（LLM）的应用程序。
    
    它提供了多种核心功能：
    
    1. 模型连接：LangChain 支持连接多种 LLM 模型，包括 OpenAI、Anthropic、本地模型等。
    这使得开发者可以轻松切换不同的模型，而无需修改大量代码。
    
    2. 提示词管理：通过 PromptTemplate，开发者可以创建可复用的提示词模板。
    这提高了代码的可维护性，并且支持变量替换和动态生成。
    
    3. 链式调用：Chain 是 LangChain 的核心概念之一。
    它允许开发者将多个组件（如 Prompt、LLM、工具等）组合成复杂的处理流程。
    常见的链包括 LLMChain、SequentialChain、RouterChain 等。
    
    4. 记忆机制：Memory 让 LLM 能够记住对话历史。
    不同类型的记忆机制适用于不同的场景：
    - BufferMemory: 保存完整历史
    - SummaryMemory: 压缩历史为摘要
    - WindowMemory: 只保留最近 N 轮对话
    
    5. RAG（检索增强生成）：RAG 是 LangChain 的重要应用场景。
    它通过检索相关文档来增强 LLM 的生成能力，让模型能够回答超出训练数据范围的问题。
    RAG 的流程包括：文档加载、文本分割、向量化、存储、检索、生成。
    
    6. Agents：Agent 是能够使用工具的智能代理。
    它可以根据用户需求自主选择和使用工具，实现更复杂的任务。
    
    7. Callbacks：回调机制允许开发者在 LLM 运行过程中监控和记录信息。
    这可以用于实现流式输出、日志记录、性能监控等功能。
    
    总的来说，LangChain 大大简化了构建 LLM 应用的复杂度，让开发者能够专注于业务逻辑。
    """
    
    # 示例1：递归字符文本分割器（推荐）
    print("\n【示例1：RecursiveCharacterTextSplitter（推荐）】")
    print("这个分割器会智能地按照字符、段落、句子等层次进行分割\n")
    
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,        # 每个块的最大字符数
        chunk_overlap=50,      # 块之间的重叠字符数（保持上下文连贯）
        length_function=len,   # 计算长度的函数
        separators=["\n\n", "\n", "。", "，", " ", ""]  # 分割优先级
    )
    
    chunks = splitter.create_documents([sample_text])
    print(f"分割成 {len(chunks)} 个块\n")
    
    for i, chunk in enumerate(chunks[:3], 1):  # 只显示前3个
        print(f"块 {i} ({len(chunk.page_content)} 字符):")
        print(f"{chunk.page_content[:150]}...\n")
    
    # 示例2：字符文本分割器（简单但不够智能）
    print("\n【示例2：CharacterTextSplitter】")
    print("这个分割器会按照字符进行分割，但不够智能\n")

    char_splitter = CharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=50,
        separator="\n"
    )
    
    char_chunks = char_splitter.create_documents([sample_text])
    print(f"分割成 {len(char_chunks)} 个块\n")
    
    # 示例3：按 token 分割（适用于有 token 限制的场景）
    print("\n【示例3：TokenTextSplitter】")
    print("注意：需要安装 tiktoken 库\n")
    
    try:
        token_splitter = TokenTextSplitter(
            chunk_size=100,      # 每个块的 token 数
            chunk_overlap=20,     # 重叠的 token 数
            encoding_name="cl100k_base"  # 编码方式（OpenAI 使用）
        )
        
        token_chunks = token_splitter.create_documents([sample_text])
        print(f"分割成 {len(token_chunks)} 个块\n")
        
    except Exception as e:
        print(f"错误: {e}")
        print("提示：需要安装 tiktoken: pip install tiktoken\n")
    
    # 示例4：自定义分割策略
    print("\n【示例4：自定义分割参数的影响】")
    print("这个分割器会按照字符进行分割，但不够智能\n")
    # 大块 + 小重叠
    large_chunk_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    large_chunks = large_chunk_splitter.create_documents([sample_text])
    print(f"大块 (500字符, 50重叠): {len(large_chunks)} 个块")
    
    # 小块 + 大重叠
    small_chunk_splitter = RecursiveCharacterTextSplitter(
        chunk_size=100,
        chunk_overlap=50
    )
    small_chunks = small_chunk_splitter.create_documents([sample_text])
    print(f"小块 (100字符, 50重叠): {len(small_chunks)} 个块")
    
    print("\n选择建议：")
    print("- chunk_size: 根据模型上下文窗口和检索需求选择（通常 200-1000）")
    print("- chunk_overlap: 通常设置为 chunk_size 的 10-20%，保持上下文连贯")
    print("- 对于代码文档，可以使用 CodeTextSplitter")
    print("- 对于 Markdown，可以使用 MarkdownTextSplitter\n")
    
    # 示例5：实际应用场景
    print("\n【示例5：实际应用场景】")
    print("""
        在实际 RAG 应用中，文本分割的步骤通常是：
        
        1. 加载文档
        2. 使用 RecursiveCharacterTextSplitter 分割
        3. 为每个块添加元数据（如来源、页码等）
        4. 向量化并存储到向量数据库
        5. 检索时，根据相似度找到相关块
        6. 将相关块作为上下文发送给 LLM
    """)
    
    print("=" * 50)
    print("示例完成！")
    print("=" * 50)

if __name__ == "__main__":
    main()

