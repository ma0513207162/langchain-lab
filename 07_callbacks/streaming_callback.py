"""
流式输出回调示例
演示如何实现流式输出和自定义回调
"""
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.callbacks.streaming_stdout import StreamingStdOutCallbackHandler
from langchain.callbacks.base import BaseCallbackHandler
from langchain_core.outputs import LLMResult
from typing import Any, Dict, List

# 加载环境变量
load_dotenv()

class CustomCallbackHandler(BaseCallbackHandler):
    """自定义回调处理器"""
    
    def on_llm_start(self, serialized: Dict[str, Any], prompts: List[str], **kwargs: Any) -> None:
        """LLM 开始时调用"""
        print("\n[回调] LLM 开始生成...")
        print(f"[回调] 提示词数量: {len(prompts)}")
    
    def on_llm_new_token(self, token: str, **kwargs: Any) -> None:
        """每个新 token 生成时调用"""
        # 这里可以自定义处理，比如保存到文件、发送到 WebSocket 等
        pass
    
    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        """LLM 结束时调用"""
        print("\n[回调] LLM 生成完成")
        print(f"[回调] 生成的 token 数: {response.llm_output.get('token_usage', {}).get('total_tokens', '未知')}")
    
    def on_llm_error(self, error: Exception, **kwargs: Any) -> None:
        """LLM 出错时调用"""
        print(f"\n[回调] LLM 错误: {error}")

def main():
    """主函数：演示回调机制的使用"""
    
    print("=" * 50)
    print("流式输出回调示例")
    print("=" * 50)
    
    # 示例1：使用 StreamingStdOutCallbackHandler 实现流式输出
    print("\n【示例1：流式输出】")
    print("问题: 请用一段话介绍 LangChain 框架\n")
    print("回答: ", end="", flush=True)
    
    llm = ChatOpenAI(
        model_name="gpt-3.5-turbo",
        temperature=0.7,
        streaming=True,  # 启用流式输出
        callbacks=[StreamingStdOutCallbackHandler()]  # 使用流式输出回调
    )
    
    response = llm.invoke("请用一段话介绍 LangChain 框架，不超过100字。")
    print("\n")  # 换行
    
    # 示例2：自定义回调处理器
    print("\n【示例2：自定义回调处理器】")
    
    custom_callback = CustomCallbackHandler()
    
    llm_with_callback = ChatOpenAI(
        model_name="gpt-3.5-turbo",
        temperature=0.7,
        callbacks=[custom_callback]
    )
    
    print("问题: 什么是人工智能？\n")
    response = llm_with_callback.invoke("什么是人工智能？请用一句话回答。")
    print(f"\n回答: {response.content}\n")
    
    # 示例3：多个回调处理器
    print("\n【示例3：多个回调处理器】")
    
    class TokenCounterCallback(BaseCallbackHandler):
        """Token 计数器回调"""
        
        def __init__(self):
            self.token_count = 0
        
        def on_llm_new_token(self, token: str, **kwargs: Any) -> None:
            self.token_count += 1
        
        def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
            print(f"[Token计数器] 总共生成了 {self.token_count} 个 token")
    
    class ProgressCallback(BaseCallbackHandler):
        """进度回调"""
        
        def on_llm_new_token(self, token: str, **kwargs: Any) -> None:
            print(".", end="", flush=True)  # 显示进度点
    
    token_counter = TokenCounterCallback()
    progress = ProgressCallback()
    
    llm_multi = ChatOpenAI(
        model_name="gpt-3.5-turbo",
        temperature=0.7,
        callbacks=[token_counter, progress]
    )
    
    print("问题: 请列出三个编程语言\n")
    print("生成中", end="", flush=True)
    response = llm_multi.invoke("请列出三个编程语言，并简要说明每个的特点。")
    print()  # 换行
    print(f"\n回答: {response.content}\n")
    
    # 示例4：在 Chain 中使用回调
    print("\n【示例4：在 Chain 中使用回调】")
    
    from langchain.chains import LLMChain
    from langchain_core.prompts import PromptTemplate
    
    class ChainCallback(BaseCallbackHandler):
        """Chain 回调"""
        
        def on_chain_start(self, serialized: Dict[str, Any], inputs: Dict[str, Any], **kwargs: Any) -> None:
            print("[Chain回调] Chain 开始执行")
            print(f"[Chain回调] 输入: {inputs}")
        
        def on_chain_end(self, outputs: Dict[str, Any], **kwargs: Any) -> None:
            print("[Chain回调] Chain 执行完成")
            print(f"[Chain回调] 输出: {outputs.get('text', '')[:100]}...")
    
    chain_callback = ChainCallback()
    
    prompt = PromptTemplate(
        input_variables=["topic"],
        template="请用三句话介绍{topic}。"
    )
    
    chain = LLMChain(
        llm=ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0.7),
        prompt=prompt,
        callbacks=[chain_callback]
    )
    
    result = chain.run("机器学习")
    print(f"\n最终结果: {result}\n")
    
    # 回调应用场景
    print("\n【回调应用场景】")
    print("""
    1. 流式输出：
       - 提升用户体验
       - 实时显示生成内容
       - 适用于聊天应用
    
    2. 日志记录：
       - 记录 LLM 调用信息
       - 监控 token 使用
       - 性能分析
    
    3. 进度显示：
       - 显示生成进度
       - 用户反馈
       - 长时间任务的进度条
    
    4. 错误处理：
       - 捕获和处理错误
       - 重试机制
       - 错误日志
    
    5. 数据收集：
       - 收集用户交互数据
       - 分析使用模式
       - 优化提示词
    """)
    
    print("=" * 50)
    print("示例完成！")
    print("=" * 50)

if __name__ == "__main__":
    main()

