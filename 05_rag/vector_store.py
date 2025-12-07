"""
向量数据库示例
演示如何使用 ChromaDB 和 FAISS 存储和检索向量
"""

import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma, FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader

# 加载环境变量
load_dotenv()

def main():
    """主函数：演示向量数据库的使用"""
    
    print("=" * 50)
    print("向量数据库示例")
    print("=" * 50)
    
    # 初始化嵌入模型
    embeddings = OpenAIEmbeddings()
    
    # 准备示例文档
    sample_texts = [
        "LangChain 是一个用于构建 LLM 应用的框架。",
        "Python 是一种高级编程语言，以简洁和可读性著称。",
        "机器学习是人工智能的一个分支，让计算机从数据中学习。",
        "向量数据库用于存储和检索高维向量数据。",
        "RAG 通过检索相关文档来增强 LLM 的生成能力。",
    ]
    
    # 示例1：使用 ChromaDB
    print("\n【示例1：ChromaDB 向量数据库】")
    
    try:
        # 创建 ChromaDB 向量存储
        # persist_directory 指定持久化目录
        vectorstore = Chroma.from_texts(
            texts=sample_texts,
            embedding=embeddings,
            persist_directory="./chroma_db",  # 持久化目录
            collection_name="langchain_docs"
        )
        
        print("向量数据库创建成功！")
        print(f"存储了 {len(sample_texts)} 个文档\n")
        
        # 相似度搜索
        query = "什么是 LangChain？"
        print(f"查询: {query}")
        results = vectorstore.similarity_search(query, k=2)
        
        print("\n检索结果:")
        for i, doc in enumerate(results, 1):
            print(f"{i}. {doc.page_content}\n")
        
        # 相似度搜索（带分数）
        print("相似度搜索（带分数）:")
        results_with_score = vectorstore.similarity_search_with_score(query, k=2)
        for i, (doc, score) in enumerate(results_with_score, 1):
            print(f"{i}. [相似度: {score:.4f}] {doc.page_content}\n")
        
        # 使用检索器
        retriever = vectorstore.as_retriever(search_kwargs={"k": 2})
        retrieved_docs = retriever.get_relevant_documents("编程语言")
        print("使用检索器检索:")
        for i, doc in enumerate(retrieved_docs, 1):
            print(f"{i}. {doc.page_content}\n")
        
    except Exception as e:
        print(f"错误: {e}\n")
    
    # 示例2：使用 FAISS
    print("\n【示例2：FAISS 向量数据库】")
    
    try:
        # 创建 FAISS 向量存储
        faiss_vectorstore = FAISS.from_texts(
            texts=sample_texts,
            embedding=embeddings
        )
        
        print("FAISS 向量数据库创建成功！\n")
        
        # 相似度搜索
        query = "人工智能相关技术"
        print(f"查询: {query}")
        results = faiss_vectorstore.similarity_search(query, k=2)
        
        print("\n检索结果:")
        for i, doc in enumerate(results, 1):
            print(f"{i}. {doc.page_content}\n")
        
        # 保存和加载 FAISS 索引
        faiss_vectorstore.save_local("./faiss_index")
        print("FAISS 索引已保存到 ./faiss_index\n")
        
        # 加载已保存的索引
        loaded_vectorstore = FAISS.load_local(
            "./faiss_index",
            embeddings,
            allow_dangerous_deserialization=True
        )
        print("FAISS 索引加载成功！\n")
        
    except Exception as e:
        print(f"错误: {e}\n")
    
    # 示例3：从文档创建向量存储
    print("\n【示例3：从文档创建向量存储】")
    
    try:
        # 创建测试文档
        if not os.path.exists("test_document.txt"):
            with open("test_document.txt", "w", encoding="utf-8") as f:
                f.write("""
LangChain 提供了多种核心功能。

模型连接：支持连接多种 LLM 模型，包括 OpenAI、Anthropic、本地模型等。

提示词管理：通过 PromptTemplate，开发者可以创建可复用的提示词模板。

链式调用：Chain 允许开发者将多个组件组合成复杂的处理流程。

记忆机制：Memory 让 LLM 能够记住对话历史。

RAG：通过检索相关文档来增强 LLM 的生成能力。

Agents：能够使用工具的智能代理。
""")
        
        # 加载文档
        loader = TextLoader("test_document.txt", encoding="utf-8")
        documents = loader.load()
        
        # 分割文档
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=200,
            chunk_overlap=50
        )
        splits = text_splitter.split_documents(documents)
        
        print(f"文档分割成 {len(splits)} 个块\n")
        
        # 创建向量存储
        doc_vectorstore = Chroma.from_documents(
            documents=splits,
            embedding=embeddings,
            persist_directory="./chroma_db_docs"
        )
        
        # 检索
        query = "LangChain 有哪些功能？"
        results = doc_vectorstore.similarity_search(query, k=3)
        
        print(f"查询: {query}\n")
        print("检索到的相关文档块:")
        for i, doc in enumerate(results, 1):
            print(f"\n块 {i}:")
            print(doc.page_content[:200] + "...")
        
    except Exception as e:
        print(f"错误: {e}\n")
    
    # 示例4：检索策略对比
    print("\n【示例4：不同检索策略】")
    print("""
    1. similarity_search: 基于余弦相似度的搜索
    2. similarity_search_with_score: 返回相似度分数
    3. max_marginal_relevance_search: MMR 搜索，平衡相关性和多样性
    4. similarity_search_by_vector: 直接使用向量搜索
    """)
    
    print("\n【ChromaDB vs FAISS】")
    print("""
    ChromaDB:
    - 优点：简单易用，支持持久化，有 Web UI
    - 缺点：性能相对较低，不适合超大规模数据
    
    FAISS:
    - 优点：性能高，适合大规模数据，Facebook 开源
    - 缺点：需要手动管理持久化，配置较复杂
    
    选择建议：
    - 小到中型项目：使用 ChromaDB
    - 大规模项目：使用 FAISS
    - 生产环境：考虑 Pinecone、Weaviate 等云端服务
    """)
    
    print("=" * 50)
    print("示例完成！")
    print("=" * 50)

if __name__ == "__main__":
    main()

