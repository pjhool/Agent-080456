
# coding: utf-8

# In[1]:


get_ipython().system('pip install langchain_mistralai langgraph langsmith langchain_community python-dotenv "httpx==0.27.2"')


# In[2]:


import os
from dotenv import load_dotenv

# .env 파일에서 환경 변수 로드
load_dotenv()

# API 키는 .env 파일에서 자동으로 로드됩니다
# .env 파일에 다음 키를 설정하세요:
# - LANGCHAIN_API_KEY
# - LANGCHAIN_TRACING_V2=true
# - LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
# - LANGCHAIN_PROJECT=ai-agent-project (또는 원하는 프로젝트 이름)
# - TAVILY_API_KEY
# - MISTRAL_API_KEY


# In[3]:


from typing import Literal
from langchain_core.messages import HumanMessage
from langchain_mistralai import ChatMistralAI
from langchain_core.tools import tool
from langgraph.graph import StateGraph, MessagesState
from langgraph.prebuilt import ToolNode
from langchain_community.tools.tavily_search import TavilySearchResults

tools = [TavilySearchResults(max_results=1)] # 도구 정의, max_results=1은 검색 결과를 하나만 반환하겠다는 의미입니다
tool_node = ToolNode(tools) # 도구를 사용하는 작업 노드를 정의, 이 노드는 그래프에서 도구 실행을 처리합니다.

# Mistral 사용
llm = ChatMistralAI(model="mistral-large-latest", temperature=0).bind_tools(tools)

def should_continue(state: MessagesState) -> Literal["tools", "__end__"]: # 대화 상태(MessagesState)를 기반으로 워크플로우를 종료할지, 도구를 호출할지 결정
    messages = state['messages']
    last_message = messages[-1]
    if "tool_calls" not in last_message.additional_kwargs:
        return "__end__"  # 마지막 메시지에 tool_calls이 없으면 대화를 종료("__end__")
    else:
        return "tools" # 그렇지 않다면 계속 진행

def call_model(state: MessagesState): # 모델 호출
    messages = state['messages']
    response = llm.invoke(messages)
    return {"messages": [response]}


# In[4]:


workflow = StateGraph(MessagesState) # 워크플로우 초기화

workflow.add_node("agent", call_model) # 노드 추가
workflow.add_node("tools", tool_node) # 노드 추가

workflow.add_edge("__start__", "agent") # 엣지 추가
workflow.add_conditional_edges(
    "agent",
    should_continue,
) # 조건부 흐름 추가
workflow.add_edge("tools", 'agent') # 도구 실행 후 다시 언어 모델 호출
app = workflow.compile() # 워크플로우 컴파일(실행 가능한 형태로 변환)


# In[5]:


from IPython.display import Image, display

try:
    display(Image(app.get_graph().draw_mermaid_png()))
except Exception:
    pass


# In[6]:


final_state = app.invoke(
    {"messages": [HumanMessage(content="가볍게 읽을 수 있는 소설책을 추천해주세요")]},
    config={"configurable": {"thread_id": 42}} # 워크플로우를 구분하기 위한 고유한 스레드 ID를 할당
)
final_state["messages"][-1].content # 최종 상태에서 답변 출력

