"""
文档加载器示例
演示如何从不同来源加载文档
"""

import os
from dotenv import load_dotenv
from langchain_community.document_loaders import (
    TextLoader,
    WebBaseLoader,
)

# 加载环境变量
load_dotenv()

def main():
    """主函数：演示各种文档加载器的使用"""
    
    print("=" * 50)
    print("文档加载器示例")
    print("=" * 50)
    
    # 示例1：加载文本文件
    print("\n【示例1：加载文本文件】")
    try:
        # 创建一个示例文本文件（如果不存在）
        if not os.path.exists("test_document.txt"):
            with open("test_document.txt", "w", encoding="utf-8") as f:
                f.write("""
                LangChain 是一个用于构建 LLM 应用的框架。

                主要功能包括：
                1. 模型连接：支持多种 LLM 模型
                2. 提示词管理：提供灵活的提示词模板
                3. 链式调用：将多个组件组合成复杂流程
                4. 记忆机制：支持对话历史管理
                5. RAG：检索增强生成
                6. Agents：智能代理

                LangChain 让开发者能够快速构建强大的 AI 应用。
                """)
        
        loader = TextLoader("test_document.txt", encoding="utf-8")
        documents = loader.load()
        
        print(f"加载了 {len(documents)} 个文档")
        print(f"文档内容预览:\n{documents[0].page_content[:200]}...\n")
        print(f"文档元数据: {documents[0].metadata}\n")
        
    except Exception as e:
        print(f"错误: {e}\n")
    
    # 示例2：加载 PDF 文件
    print("\n【示例2：加载 PDF 文件】")
    print("注意：需要先准备一个 PDF 文件（如 sample.pdf）")
    
    # 这里只是演示代码，实际使用时需要提供 PDF 文件路径
    # loader = PyPDFLoader("sample.pdf")
    # documents = loader.load()
    # print(f"加载了 {len(documents)} 页")
    
    print("PDF 加载器代码示例：")
    print("""
    from langchain_community.document_loaders import PyPDFLoader
    
    loader = PyPDFLoader("sample.pdf")
    documents = loader.load()
    # 每页是一个文档对象
    for doc in documents:
        print(doc.page_content)
        print(doc.metadata)  # 包含页码等信息
    """)
    
    # 示例3：加载网页内容
    print("\n【示例3：加载网页内容】")
    try:
        # 加载 LangChain 官方文档页面
        loader = WebBaseLoader("https://python.langchain.com/docs/get_started/introduction")
        documents = loader.load()
        
        print(f"加载了 {len(documents)} 个文档")
        print(f"网页内容预览:\n{documents[0].page_content[:300]}...\n")
        print(f"网页元数据: {documents[0].metadata}\n")
        
    except Exception as e:
        print(f"错误: {e}")
        print("提示：可能需要网络连接或网页 URL 已更改\n")
    
    # 示例4：批量加载多个文件
    print("\n【示例4：批量加载多个文件】")
    
    def load_multiple_text_files(file_paths):
        """批量加载多个文本文件"""
        all_documents = []
        for file_path in file_paths:
            try:
                loader = TextLoader(file_path, encoding="utf-8")
                docs = loader.load()
                all_documents.extend(docs)
                print(f"成功加载: {file_path}")
            except Exception as e:
                print(f"加载失败 {file_path}: {e}")
        return all_documents
    
    # 示例：如果有多个文件
    # file_list = ["doc1.txt", "doc2.txt", "doc3.txt"]
    # all_docs = load_multiple_text_files(file_list)
    # print(f"\n总共加载了 {len(all_docs)} 个文档")
    
    print("\n批量加载代码示例：")
    print("""
    file_list = ["doc1.txt", "doc2.txt", "doc3.txt"]
    all_docs = load_multiple_text_files(file_list)
    """)
    
    # 其他可用的文档加载器
    print("\n【其他可用的文档加载器】")
    print("""
    - CSVLoader: 加载 CSV 文件
    - JSONLoader: 加载 JSON 文件
    - UnstructuredHTMLLoader: 加载 HTML 文件
    - UnstructuredMarkdownLoader: 加载 Markdown 文件
    - DirectoryLoader: 加载整个目录的文件
    - UnstructuredEmailLoader: 加载邮件文件
    - UnstructuredPowerPointLoader: 加载 PPT 文件
    - UnstructuredWordDocumentLoader: 加载 Word 文档
    """)
    
    print("=" * 50)
    print("示例完成！")
    print("=" * 50)

if __name__ == "__main__":
    main()

