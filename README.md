# LangChain-All-In-One-Learning

一个全面的 LangChain 学习项目，从基础到高级，帮助开发者系统掌握 LangChain 框架的核心概念和实战应用。

## 📚 项目简介

本项目是一个教学级的 LangChain 学习资源，涵盖了 LangChain 框架的核心模块：

- **Models (I/O)**: 连接各种 LLM 模型（OpenAI、Anthropic、Ollama）
- **Prompts**: Prompt 模板和少样本学习
- **Chains**: 链式调用（基础链、顺序链、路由链）
- **Memory**: 记忆机制（缓冲区、摘要、窗口记忆）
- **RAG**: 检索增强生成（文档加载、文本分割、向量数据库、检索器）
- **Agents**: 智能代理（工具使用、自定义工具）
- **Callbacks**: 回调机制（流式输出、日志监控）

## 🚀 环境搭建

### 1. 克隆项目

```bash
git clone <your-repo-url>
cd LangChain-All-In-One-Learning
```

### 2. 创建虚拟环境（推荐）

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### 3. 安装依赖

```bash
pip install -r requirements.txt
```

### 4. 配置环境变量

复制 `.env.example` 文件为 `.env`，并填入你的 API Key：

```bash
# Windows
copy .env.example .env

# Linux/Mac
cp .env.example .env
```

编辑 `.env` 文件，填入你的 API Key：

```env
# OpenAI API Key
OPENAI_API_KEY=your_openai_api_key_here

# Anthropic API Key (可选)
ANTHROPIC_API_KEY=your_anthropic_api_key_here

# Ollama 配置（如果使用本地模型）
OLLAMA_BASE_URL=http://localhost:11434
```

**注意**: 
- 至少需要配置 `OPENAI_API_KEY` 才能运行大部分示例
- 使用 Ollama 需要先安装并启动 Ollama 服务：https://ollama.ai/

## 📁 项目结构

```
LangChain-All-In-One-Learning/
├── README.md                 # 项目说明文档
├── requirements.txt          # Python 依赖包
├── .env.example             # 环境变量示例文件
├── .gitignore               # Git 忽略文件
│
├── 01_models/               # Models 模块
│   ├── __init__.py
│   ├── openai_model.py      # OpenAI 模型示例
│   ├── anthropic_model.py   # Anthropic Claude 模型示例
│   └── ollama_model.py      # Ollama 本地模型示例
│
├── 02_prompts/              # Prompts 模块
│   ├── __init__.py
│   ├── prompt_template.py   # Prompt 模板示例
│   └── few_shot_prompt.py   # 少样本学习示例
│
├── 03_chains/               # Chains 模块
│   ├── __init__.py
│   ├── llm_chain.py         # 基础 LLM 链
│   ├── sequential_chain.py  # 顺序链示例
│   └── router_chain.py      # 路由链示例
│
├── 04_memory/               # Memory 模块
│   ├── __init__.py
│   ├── buffer_memory.py     # 缓冲区记忆
│   ├── summary_memory.py    # 摘要记忆
│   └── window_memory.py     # 窗口记忆
│
├── 05_rag/                  # RAG 模块（重点）
│   ├── __init__.py
│   ├── document_loader.py   # 文档加载器
│   ├── text_splitter.py     # 文本分割器
│   ├── vector_store.py      # 向量数据库
│   └── rag_complete.py      # 完整 RAG 流程
│
├── 06_agents/               # Agents 模块
│   ├── __init__.py
│   ├── simple_agent.py      # 简单 Agent 示例
│   └── custom_tools_agent.py # 自定义工具 Agent
│
└── 07_callbacks/            # Callbacks 模块
    ├── __init__.py
    └── streaming_callback.py # 流式输出回调
```

## 🎯 核心模块说明

### 1. Models (I/O)

**原理**: LangChain 提供了统一的接口来连接不同的 LLM 模型，无论是云端 API 还是本地模型。

**关键概念**:
- `ChatOpenAI`: OpenAI 的聊天模型接口
- `ChatAnthropic`: Anthropic Claude 模型接口
- `ChatOllama`: 本地 Ollama 模型接口

**运行示例**:
```bash
python 01_models/openai_model.py
python 01_models/anthropic_model.py
python 01_models/ollama_model.py
```

### 2. Prompts

**原理**: Prompt 模板允许我们动态生成提示词，提高代码复用性和可维护性。

**关键概念**:
- `PromptTemplate`: 基础提示词模板，支持变量替换
- `FewShotPromptTemplate`: 少样本学习模板，通过示例引导模型行为

**运行示例**:
```bash
python 02_prompts/prompt_template.py
python 02_prompts/few_shot_prompt.py
```

### 3. Chains

**原理**: Chain 将多个组件串联起来，实现复杂的 LLM 应用流程。

**关键概念**:
- `LLMChain`: 最基础的链，将 Prompt 和 LLM 组合
- `SequentialChain`: 顺序执行多个链，前一个链的输出作为后一个链的输入
- `RouterChain`: 根据输入内容路由到不同的链

**运行示例**:
```bash
python 03_chains/llm_chain.py
python 03_chains/sequential_chain.py
python 03_chains/router_chain.py
```

### 4. Memory

**原理**: Memory 机制让 LLM 能够记住对话历史，实现多轮对话。

**关键概念**:
- `BufferMemory`: 保存完整的对话历史
- `SummaryMemory`: 将历史对话压缩为摘要，节省 token
- `WindowMemory`: 只保留最近 N 轮对话

**运行示例**:
```bash
python 04_memory/buffer_memory.py
python 04_memory/summary_memory.py
python 04_memory/window_memory.py
```

### 5. RAG (Retrieval-Augmented Generation)

**原理**: RAG 通过检索相关文档来增强 LLM 的生成能力，让模型能够回答超出训练数据范围的问题。

**关键流程**:
1. **文档加载**: 从各种来源（PDF、TXT、网页等）加载文档
2. **文本分割**: 将长文档分割成小块，便于向量化
3. **向量化存储**: 使用嵌入模型将文本转换为向量，存入向量数据库
4. **检索**: 根据用户问题检索相关文档片段
5. **生成**: 将检索到的上下文和问题一起发送给 LLM 生成答案

**关键概念**:
- `DocumentLoader`: 文档加载器（PyPDFLoader, TextLoader 等）
- `TextSplitter`: 文本分割器（RecursiveCharacterTextSplitter 等）
- `VectorStore`: 向量数据库（ChromaDB, FAISS 等）
- `Retriever`: 检索器，从向量数据库中检索相关文档

**运行示例**:
```bash
# 先准备一个测试文档（如 test_document.txt）
python 05_rag/document_loader.py
python 05_rag/text_splitter.py
python 05_rag/vector_store.py
python 05_rag/rag_complete.py
```

**预期输出**: RAG 系统会检索相关文档片段，并基于这些上下文生成准确的答案。

### 6. Agents

**原理**: Agent 是能够使用工具的智能代理，可以根据用户需求自主选择和使用工具。

**关键概念**:
- `Agent`: 智能代理，能够理解用户意图并选择工具
- `Tool`: 工具，可以是搜索、计算、自定义函数等
- `AgentExecutor`: Agent 执行器，负责运行 Agent 和工具

**运行示例**:
```bash
python 06_agents/simple_agent.py
python 06_agents/custom_tools_agent.py
```

**预期输出**: Agent 会根据问题自动选择工具（如搜索、计算器），并返回结果。

### 7. Callbacks

**原理**: Callbacks 允许我们在 LLM 运行过程中监控和记录信息，实现流式输出、日志记录等功能。

**关键概念**:
- `StreamingStdOutCallbackHandler`: 流式输出处理器
- `BaseCallbackHandler`: 自定义回调处理器基类

**运行示例**:
```bash
python 07_callbacks/streaming_callback.py
```

**预期输出**: 你会看到 LLM 的回复以流式方式逐字输出，而不是等待完整回复。

## 📝 使用建议

1. **按顺序学习**: 建议按照目录编号顺序学习，从 Models 开始，逐步深入
2. **动手实践**: 每个模块都有可运行的示例，建议修改代码并观察输出
3. **理解原理**: 不要只关注代码，理解每个模块的设计原理和适用场景
4. **组合应用**: 尝试将不同模块组合使用，如 RAG + Memory + Agent

## 🔧 常见问题

### Q: 如何选择使用哪个模型？
A: 
- **OpenAI**: 功能最全面，需要 API Key，有使用费用
- **Anthropic**: Claude 模型，安全性好，需要 API Key
- **Ollama**: 本地运行，免费，但需要本地安装模型

### Q: RAG 中的向量数据库如何选择？
A: 
- **ChromaDB**: 简单易用，适合小到中型项目
- **FAISS**: Facebook 开源，性能好，适合大规模数据
- **Pinecone/Weaviate**: 云端服务，适合生产环境

### Q: 如何优化 RAG 的检索效果？
A: 
- 调整文本分割的 chunk_size 和 chunk_overlap
- 尝试不同的检索策略（相似度搜索、MMR 等）
- 使用更好的嵌入模型
- 添加元数据过滤

## 📚 扩展学习

- [LangChain 官方文档](https://python.langchain.com/)
- [LangChain GitHub](https://github.com/langchain-ai/langchain)
- [LangChain 中文社区](https://github.com/langchain-ai/langchain)

## 📄 许可证

本项目仅供学习使用。

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

---

**Happy Learning! 🎉**

