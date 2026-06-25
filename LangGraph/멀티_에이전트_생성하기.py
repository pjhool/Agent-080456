
# coding: utf-8

# In[1]:


get_ipython().system('pip install langgraph langchain langchain_mistralai langchain_community python-dotenv "httpx==0.27.2"')


# In[2]:


import os
from dotenv import load_dotenv

# .env 파일에서 환경 변수 로드
load_dotenv()

# OpenAI 또는 Gemini 중 선택 (아래 중 하나의 옵션을 선택하세요)

# Mistral 사용
from langchain_mistralai import ChatMistralAI
llm = ChatMistralAI(model="mistral-large-latest", temperature=0, streaming=True)


# In[22]:


from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA

def analyze_question(state): # 사용자 질문을 분석하여 코드 질문인지 일반 질문인지 분류
    # 전역 llm 변수 사용 (위에서 정의된 llm)
    prompt = PromptTemplate.from_template("""
    당신은 사용자 질문이 기술적인 코드 관련 질문인지 일반적인 질문인지 정의해야 하는 에이전트입니다.
    Question : {input}
    질문을 분석하세요. 질문이 기술적 개발에 관한 것이라면 "code"라고 답변하고, 그렇지 않다면 "general"이라고 답변하세요".
    당신의 답변 (code/general) :
    """)
    chain = prompt | llm
    response = chain.invoke({"input": state["input"]})
    decision = response.content.strip().lower()
    return {"decision": decision, "input": state["input"]}

def code_question(state): # 코드 질문에 대해 단계별로 자세히 답변 생성
    # 전역 llm 변수 사용
    prompt = PromptTemplate.from_template(
        "당신은 소프트웨어 엔지니어입니다. 이 질문에 대해 단계별로 자세히 답변하세요 : {input}"
    )
    chain = prompt | llm
    response = chain.invoke({"input": state["input"]})
    return {"output": response}

def general_question(state): # 일반 질문에 대해 간결하고 일반적인 답변 생성
    # 전역 llm 변수 사용
    prompt = PromptTemplate.from_template(
        "질문에 대해 일반적이고 간결하게 답변하세요: {input}"
    )
    chain = prompt | llm
    response = chain.invoke({"input": state["input"]})
    return {"output": response}


# In[23]:


from langgraph.graph import StateGraph, END
from typing import Annotated, TypedDict

class AgentState(TypedDict):
    input: str
    output: str
    decision: str # 질문의 유형 ("코드 질문" 혹은 "일반 질문").

workflow = StateGraph(AgentState) # 상태 기반 워크플로우 정의

workflow.add_node("analyze", analyze_question) # 질문 유형 분석, analyze_question 함수 실행
workflow.add_node("code_agent", code_question)
workflow.add_node("generic_agent", general_question)

workflow.add_conditional_edges(
    "analyze",
    lambda x: x["decision"], # "analyze" 단계에서 decision 값에 따라 다음 상태로 전이
    {
        "code": "code_agent",
        "general": "generic_agent"
    }
)

workflow.set_entry_point("analyze") # 워크플로우의 시작 노드를 "analyze"로 설정
workflow.add_edge("code_agent", END) # code_agent 단계가 완료되면 워크플로우 종료
workflow.add_edge("generic_agent", END)

graph = workflow.compile()


# In[24]:


from IPython.display import Image, display

try:
    display(Image(graph.get_graph().draw_mermaid_png()))
except Exception:
    pass


# In[25]:


graph.invoke({"input" : "프롬프트란?"})


# In[29]:


graph.invoke({"input" : "숫자 입력을 요청하고, 숫자가 아닌 경우 '잘못된 입력'이라는 메시지를 출력하는 코드를 작성해주세요."})

