import aiosqlite
from uuid import uuid4

from langchain.agents import create_agent
from langchain.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from app.core.config import get_settings
from app.llm.models import get_chat_model
from app.middleware.stacks import default_stack
from app.prompts.loader import get_prompt
from app.rag.vectorstore import get_vector_store
from app.schemas.agent import AgentReply, Source, ToolCall
from app.tools.knowledge.handbook import file_search
from app.tools.mcp.orders import orders_mcp


class ClauseAgent:
    def __init__(self, checkpointer: AsyncSqliteSaver, orders_tools: list):
        self.checkpointer = checkpointer
        self.settings = get_settings()
        self.store = get_vector_store(settings=self.settings)

        self.agent = create_agent(
            model=get_chat_model(settings=self.settings),
            tools=[
                file_search(store=self.store, top_k=self.settings.top_k),
                *orders_tools
            ],
            system_prompt=get_prompt(
                name="support/system", version=self.settings.system_prompt_version
            ),
            middleware=default_stack(self.settings),
            checkpointer=checkpointer,
        )

    @classmethod
    async def create(cls):
        conn = await aiosqlite.connect("memory.db", check_same_thread=False)

        async with orders_mcp() as mcp:
            orders_mcp_tools = await mcp.list_tools()

        return cls(checkpointer=AsyncSqliteSaver(conn), orders_tools=orders_mcp_tools)

    # instance method
    async def ask(self, question: str, thread_id: str | None = None) -> AgentReply:
        thread_id = thread_id or str(uuid4())  # no id = new conversation

        result = await self.agent.ainvoke(
            {"messages": [HumanMessage(question)]},
            config={"configurable": {"thread_id": thread_id}},
        )
        messages = result["messages"]

        tool_calls: list[ToolCall] = []  # tools the LLM chose to call
        sources: list[Source] = []  # chunks those tools returned
        for message in messages:
            # 1. The LLM asked for a tool -> record name + args
            if isinstance(message, AIMessage):
                tool_calls.extend(
                    ToolCall(name=call["name"], args=call["args"])
                    for call in message.tool_calls
                )

            # 2. The tool answered -> collect its sources (the artifact)
            if isinstance(message, ToolMessage) and message.name == "search_handbook" and message.artifact:
                sources.extend(message.artifact)

        return AgentReply(
            answer=messages[-1].text,
            thread_id=thread_id,
            tool_calls=tool_calls,
            sources=sources,
        )

    async def close(self):
        await self.checkpointer.conn.close()
        self.store.client.close()
