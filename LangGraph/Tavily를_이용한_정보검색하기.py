
# coding: utf-8

# In[1]:


get_ipython().system('pip install langgraph langchain langchain_mistralai tavily-python langchain_community python-dotenv "httpx==0.27.2"')


# In[2]:


import os
from dotenv import load_dotenv

# .env 파일에서 환경 변수 로드
load_dotenv()

# API 키는 .env 파일에서 자동으로 로드됩니다
# .env 파일에 다음 키를 설정하세요:
# - TAVILY_API_KEY
# - MISTRAL_API_KEY


# In[3]:


from langchain_community.tools.tavily_search import TavilySearchResults
from langgraph.prebuilt import ToolExecutor

tools = [TavilySearchResults(max_results=1)] # 도구 설정, 'max_results=1'은 검색 결과에서 최대 1개의 결과만 반환하도록 설정한다는 의미입니다
tool_executor = ToolExecutor(tools) # 도구를 실행할 수 있는 객체를 생성


# In[4]:


from langchain_mistralai import ChatMistralAI

# Mistral 사용
model = ChatMistralAI(model="mistral-large-latest", temperature=0, streaming=True)


# In[5]:


from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages

class AgentState(TypedDict): # 에이전트 상태 정의 (AgentState 클래스는 딕셔너리처럼 동작)
    messages: Annotated[list, add_messages]


# In[6]:


from langgraph.prebuilt import ToolInvocation # 특정 도구를 호출하기 위해 필요한 정보(도구 이름과 입력값)를 캡슐화하는 LangGraph 클래스
import json
from langchain_core.messages import FunctionMessage # 도구 호출의 결과를 메시지 형식으로 표현

def should_continue(state): # 상태 검사
    messages = state['messages']
    last_message = messages[-1] # 메시지 히스토리에서 가장 최근 메시지를 가져옵니다
    if not getattr(last_message, 'tool_calls', None):
        return "end"
    else:
        return "continue"

def call_model(state): # 모델 호출
    messages = state['messages']
    response = model.invoke(messages) # 모델에 메시지를 전달하고 응답을 생성
    return {"messages": [response]}

def call_tool(state): # 도구 호출
    messages = state['messages']
    last_message = messages[-1]
    action = ToolInvocation(
        tool=last_message.additional_kwargs["function_call"]["name"],
        tool_input=json.loads(last_message.additional_kwargs["function_call"]["arguments"]),
    ) # 도구 호출 준비
    response = tool_executor.invoke(action) # 도구 실행
    function_message = FunctionMessage(content=str(response), name=action.tool) # 도구 실행 결과를 메시지로 캡슐화

    return {"messages": [function_message]}


# In[7]:


from langgraph.graph import StateGraph, START, END

workflow = StateGraph(AgentState) # 워크플로우 초기화
workflow.add_edge(START, "agent") # 워크플로우의 시작점(START)과 첫 번째 노드("agent")를 연결

workflow.add_node("agent", call_model) # call_model 함수(모델 호출) 실행하는 노드 추
workflow.add_node("tools", call_tool) # call_tool 함수(도구 호출) 실행하는 노드 추

workflow.add_conditional_edges(
    "agent",
    should_continue,
    {
        "continue": "tools",
        "end": END
    }
) # 노드("agent")에서 'should_continue' 함수의 결과에 따라 다음 작업을 결정

workflow.add_edge('tools', 'agent') # 작업이 반복적으로 실행될 수 있도록 "action" 노드(call_tool)에서 "agent" 노드(call_model)로 다시 돌아갑니다.
graph = workflow.compile() # 정의된 워크플로우를 실행 가능한 형태로 컴파일합니다


# In[8]:


from IPython.display import Image, display

try:
    display(Image(graph.get_graph().draw_mermaid_png())) # 그래프로 시각화
except Exception: # 예외 처리
    pass


# In[9]:


from langchain_core.messages import HumanMessage # HumanMessage: 사용자가 입력한 메시지를 나타내는 객체

inputs = {"messages": [HumanMessage(content="인간의 경제적 활동과 날씨의 관계는?")]} # 사용자 입력 데이터
graph.invoke(inputs) # 워크플로우 실행

