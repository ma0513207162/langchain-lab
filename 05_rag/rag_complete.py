"""
完整的 RAG 流程示例
演示从文档加载到最终生成的完整流程
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate

# 加载环境变量
load_dotenv()

def create_sample_document():
    """创建示例文档"""
    if not os.path.exists("rag_document.txt"):
        content = """
LangChain 框架详解

LangChain 是一个用于构建基于大语言模型（LLM）应用程序的框架。它提供了丰富的工具和组件，让开发者能够快速构建强大的 AI 应用。

核心组件

1. Models（模型）
LangChain 支持连接多种 LLM 模型：
- OpenAI 的 GPT 系列模型（GPT-3.5, GPT-4）
- Anthropic 的 Claude 模型
- 本地模型（通过 Ollama）
- 其他开源模型

2. Prompts（提示词）
PromptTemplate 允许开发者创建可复用的提示词模板，支持变量替换和动态生成。
FewShotPromptTemplate 支持少样本学习，通过示例引导模型行为。

3. Chains（链）
Chain 是 LangChain 的核心概念，将多个组件组合成复杂的处理流程：
- LLMChain: 基础的 LLM 链
- SequentialChain: 顺序执行多个链
- RouterChain: 根据输入路由到不同的链

4. Memory（记忆）
Memory 机制让 LLM 能够记住对话历史：
- BufferMemory: 保存完整的对话历史
- SummaryMemory: 将历史压缩为摘要
- WindowMemory: 只保留最近 N 轮对话

5. RAG（检索增强生成）
RAG 是 LangChain 的重要应用场景，流程包括：
- 文档加载：从各种来源加载文档
- 文本分割：将长文档分割成小块
- 向量化：使用嵌入模型将文本转换为向量
- 存储：将向量存入向量数据库
- 检索：根据问题检索相关文档
- 生成：将检索到的上下文和问题一起发送给 LLM

6. Agents（代理）
Agent 是能够使用工具的智能代理，可以根据用户需求自主选择和使用工具。

7. Callbacks（回调）
回调机制允许开发者在 LLM 运行过程中监控和记录信息，实现流式输出、日志记录等功能。

应用场景

LangChain 适用于多种应用场景：
- 智能问答系统
- 文档检索和总结
- 代码生成和审查
- 数据分析助手
- 聊天机器人
- 知识库系统

优势

1. 模块化设计：各个组件可以独立使用，也可以组合使用
2. 易于扩展：支持自定义组件和工具
3. 丰富的集成：支持多种模型、数据库、工具
4. 活跃的社区：持续更新和完善

总结

LangChain 大大简化了构建 LLM 应用的复杂度，让开发者能够专注于业务逻辑，快速构建强大的 AI 应用。
"""
        with open("rag_document.txt", "w", encoding="utf-8") as f:
            f.write(content)
        print("已创建示例文档: rag_document.txt\n")

def main():
    """主函数：演示完整的 RAG 流程"""
    
    print("=" * 50)
    print("完整 RAG 流程示例")
    print("=" * 50)
    
    # 步骤1：创建示例文档
    print("\n【步骤1：准备文档】")
    create_sample_document()
    
    # 步骤2：加载文档
    print("【步骤2：加载文档】")
    loader = TextLoader("rag_document.txt", encoding="utf-8")
    documents = loader.load()
    print(f"成功加载文档，共 {len(documents)} 个文档\n")
    
    # 步骤3：文本分割
    print("【步骤3：文本分割】")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,      # 每个块 300 字符
        chunk_overlap=50,    # 重叠 50 字符
        length_function=len
    )
    splits = text_splitter.split_documents(documents)
    print(f"文档分割成 {len(splits)} 个块\n")
    
    # 显示分割结果
    print("前 3 个文档块预览:")
    for i, split in enumerate(splits[:3], 1):
        print(f"\n块 {i} ({len(split.page_content)} 字符):")
        print(split.page_content[:150] + "...")
    
    # 步骤4：创建向量存储
    print("\n\n【步骤4：创建向量存储】")
    embeddings = OpenAIEmbeddings()
    
    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
        persist_directory="./chroma_rag_db"
    )
    print("向量数据库创建成功！\n")
    
    # 步骤5：创建检索器
    print("【步骤5：创建检索器】")
    retriever = vectorstore.as_retriever(
        search_type="similarity",  # 相似度搜索
        search_kwargs={"k": 3}     # 返回最相关的 3 个文档块
    )
    print("检索器创建成功！\n")
    
    # 步骤6：测试检索
    print("【步骤6：测试检索功能】")
    test_queries = [
        "LangChain 有哪些核心组件？",
        "什么是 RAG？",
        "LangChain 适用于哪些场景？"
    ]
    
    for query in test_queries:
        print(f"\n查询: {query}")
        docs = retriever.get_relevant_documents(query)
        print(f"检索到 {len(docs)} 个相关文档块:")
        for i, doc in enumerate(docs, 1):
            print(f"  {i}. {doc.page_content[:100]}...")
    
    # 步骤7：创建 RAG 链
    print("\n\n【步骤7：创建 RAG 链】")
    
    # 自定义提示词模板
    template = """使用以下上下文信息回答用户的问题。
    如果你不知道答案，就说你不知道，不要编造答案。

    上下文信息：
    {context}

    问题：{question}

    请提供详细、准确的回答："""
    
    QA_PROMPT = PromptTemplate(
        template=template,
        input_variables=["context", "question"]
    )
    
    # 初始化 LLM
    llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0)
    
    # 创建 RAG 链
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",  # 将所有检索到的文档作为上下文
        retriever=retriever,
        return_source_documents=True,  # 返回源文档
        chain_type_kwargs={"prompt": QA_PROMPT}
    )
    
    print("RAG 链创建成功！\n")
    
    # 步骤8：使用 RAG 链回答问题
    print("【步骤8：使用 RAG 链回答问题】\n")
    
    questions = [
        "LangChain 有哪些核心组件？请简要说明。",
        "RAG 的完整流程是什么？",
        "LangChain 适用于哪些应用场景？",
        "LangChain 的主要优势是什么？"
    ]
    
    for i, question in enumerate(questions, 1):
        print(f"问题 {i}: {question}")
        print("-" * 50)
        
        result = qa_chain.invoke({"query": question})
        
        print(f"回答:\n{result['result']}\n")
        
        # 显示使用的源文档
        print("参考的文档块:")
        for j, doc in enumerate(result['source_documents'], 1):
            print(f"  {j}. {doc.page_content[:150]}...")
        
        print("\n" + "=" * 50 + "\n")
    
    # 步骤9：优化建议
    print("\n【步骤9：RAG 优化建议】")
    print("""
    1. 文本分割优化：
       - 根据文档类型调整 chunk_size 和 chunk_overlap
       - 对于代码文档，使用 CodeTextSplitter
       - 对于结构化文档，考虑按章节分割
    
    2. 检索优化：
       - 尝试不同的检索策略（similarity, MMR）
       - 调整检索的文档数量（k 值）
       - 添加元数据过滤
    
    3. 提示词优化：
       - 明确指示模型使用上下文信息
       - 要求模型引用来源
       - 处理"不知道"的情况
    
    4. 向量数据库选择：
       - 小规模：ChromaDB
       - 大规模：FAISS
       - 生产环境：Pinecone、Weaviate
    
    5. 评估和监控：
       - 评估检索质量
       - 监控生成质量
       - 收集用户反馈
    """)
    
    print("=" * 50)
    print("RAG 流程演示完成！")
    print("=" * 50)

if __name__ == "__main__":
    main()

