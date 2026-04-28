import os
import json
from typing import Annotated, Callable, Any
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langgraph.graph import MessagesState, StateGraph, END
from langgraph.graph.message import add_messages
from langchain_core.messages import AnyMessage, AIMessage
from langchain_core.runnables import RunnableConfig

from storage.memory.memory_saver import get_memory_saver
from tools.storyboard_tool import generate_storyboard

LLM_CONFIG = "config/agent_llm_config.json"

# 默认保留最近 20 轮对话 (40 条消息)
MAX_MESSAGES = 40

def _windowed_messages(old, new):
    """滑动窗口: 只保留最近 MAX_MESSAGES 条消息"""
    return add_messages(old, new)[-MAX_MESSAGES:] # type: ignore

class AgentState(MessagesState):
    messages: Annotated[list[AnyMessage], _windowed_messages]

def split_message_output(content: str) -> list:
    """
    将 Agent 的输出按照特殊标记拆分成多个独立的消息内容

    支持两种格式:
    1. 两部分: 分析内容 + 提示词
    2. 三部分: 分析内容(包含分镜) + 提示词

    Args:
        content: Agent 的原始输出内容

    Returns:
        拆分后的消息内容列表
    """
    if "【ANALYSIS_START】" not in content or "【PROMPT_START】" not in content:
        # 如果没有特殊标记，返回原始内容
        return [content]

    messages = []

    # 提取分析部分
    analysis_start = content.find("【ANALYSIS_START】")
    analysis_end = content.find("【ANALYSIS_END】")
    if analysis_start != -1 and analysis_end != -1:
        analysis_content = content[analysis_start + len("【ANALYSIS_START】"):analysis_end].strip()
        # 清理标记
        analysis_content = analysis_content.replace("【ANALYSIS_START】", "").replace("【ANALYSIS_END】", "")
        messages.append(analysis_content)

    # 提取提示词部分
    prompt_start = content.find("【PROMPT_START】")
    prompt_end = content.find("【PROMPT_END】")
    if prompt_start != -1 and prompt_end != -1:
        prompt_content = content[prompt_start + len("【PROMPT_START】"):prompt_end].strip()
        # 清理标记
        prompt_content = prompt_content.replace("【PROMPT_START】", "").replace("【PROMPT_END】", "")
        messages.append(prompt_content)

    return messages

def _post_process_agent_output(output: dict) -> dict:
    """
    后处理 Agent 的输出，将包含特殊分隔符的消息拆分为多个独立消息

    Args:
        output: Agent 的原始输出

    Returns:
        处理后的输出
    """
    if "messages" not in output:
        return output

    messages = output["messages"]
    if not messages:
        return output

    # 查找最后一个 AI 消息
    last_ai_message = None
    last_ai_index = -1

    for i, msg in enumerate(reversed(messages)):
        if isinstance(msg, AIMessage):
            last_ai_index = len(messages) - 1 - i
            last_ai_message = msg
            break

    if not last_ai_message:
        return output

    # 获取消息内容
    if isinstance(last_ai_message.content, str):
        content = last_ai_message.content
    elif isinstance(last_ai_message.content, list):
        # 如果是 list 类型，合并为字符串
        content = ""
        for item in last_ai_message.content:
            if isinstance(item, dict) and item.get("type") == "text":
                content += item.get("text", "")
            elif isinstance(item, str):
                content += item
    else:
        # 其他类型，转为字符串
        content = str(last_ai_message.content)

    # 拆分消息
    split_contents = split_message_output(content)

    if len(split_contents) <= 1:
        # 没有需要拆分的内容，返回原始输出
        return output

    # 创建两个新的 AIMessage
    new_messages = []
    for split_content in split_contents:
        new_message = AIMessage(
            content=split_content,
            response_metadata=last_ai_message.response_metadata
        )
        new_messages.append(new_message)

    # 替换原来的 AI 消息
    processed_messages = messages[:last_ai_index] + new_messages

    output["messages"] = processed_messages
    return output

class AgentWrapper:
    """
    Agent 包装器，用于拦截和处理 Agent 的输出
    """
    def __init__(self, base_agent):
        self._base_agent = base_agent

    def invoke(self, input_data: dict, config: RunnableConfig, **kwargs) -> dict:
        """调用 Agent 并后处理输出"""
        # 调用原始 Agent
        output = self._base_agent.invoke(input_data, config=config, **kwargs)

        # 后处理输出，拆分消息
        return _post_process_agent_output(output)

    def stream(self, input_data: dict, config: RunnableConfig, **kwargs):
        """流式调用 Agent"""
        # 注意：流式输出暂不支持消息拆分
        yield from self._base_agent.stream(input_data, config=config, **kwargs)

    async def astream(self, input_data: dict, config: RunnableConfig, **kwargs):
        """异步流式调用 Agent"""
        # 注意：流式输出暂不支持消息拆分
        async for chunk in self._base_agent.astream(input_data, config=config, **kwargs):
            yield chunk

    async def ainvoke(self, input_data: dict, config: RunnableConfig, **kwargs):
        """异步调用 Agent 并后处理输出"""
        # 调用原始 Agent
        output = await self._base_agent.ainvoke(input_data, config=config, **kwargs)

        # 后处理输出，拆分消息
        return _post_process_agent_output(output)

    def get_graph(self):
        """获取底层的 graph 对象"""
        return self._base_agent.get_graph()

    def get_state(self, config: RunnableConfig):
        """获取状态"""
        return self._base_agent.get_state(config)

    def update_state(self, config: RunnableConfig, values: dict):
        """更新状态"""
        return self._base_agent.update_state(config, values)

    # 代理其他属性和方法
    def __getattr__(self, name: str) -> Any:
        return getattr(self._base_agent, name)

def build_agent(ctx=None):
    """
    构建即梦2.0视频生成提示词优化Agent

    这个Agent能够:
    1. 根据纯文本描述智能优化提示词
    2. 根据上传的图片智能分析美术风格并优化提示词
    3. 支持多模态输入(文本+图片)
    4. 输出会自动拆分为两个独立的对话泡泡（分析内容 + 优化后的提示词）
    5. 支持生成16宫格视频分镜（当用户要求时）
    """
    workspace_path = os.getenv("COZE_WORKSPACE_PATH", "/workspace/projects")
    config_path = os.path.join(workspace_path, LLM_CONFIG)

    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = json.load(f)

    api_key = os.getenv("COZE_WORKLOAD_IDENTITY_API_KEY")
    base_url = os.getenv("COZE_INTEGRATION_MODEL_BASE_URL")

    llm = ChatOpenAI(
        model=cfg['config'].get("model"),
        api_key=api_key,
        base_url=base_url,
        temperature=cfg['config'].get('temperature', 0.7),
        streaming=True,
        timeout=cfg['config'].get('timeout', 600),
        extra_body={
            "thinking": {
                "type": cfg['config'].get('thinking', 'disabled')
            }
        }
    )

    # 准备工具列表
    tools = [generate_storyboard]

    # 创建基础的 Agent
    base_agent = create_agent(
        model=llm,
        system_prompt=cfg.get("sp"),
        tools=tools,
        checkpointer=get_memory_saver(),
        state_schema=AgentState,
    )

    # 返回包装后的 Agent
    return AgentWrapper(base_agent)
