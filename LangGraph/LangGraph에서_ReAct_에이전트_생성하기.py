
# coding: utf-8

# In[ ]:


get_ipython().system('pip install langgraph langchain-community langchain_mistralai tavily-python python-dotenv "httpx==0.27.2"')


# In[ ]:


import os
from dotenv import load_dotenv

# .env 파일에서 환경 변수 로드
load_dotenv()

# API 키는 .env 파일에서 자동으로 로드됩니다
# .env 파일에 다음 키를 설정하세요:
# - TAVILY_API_KEY
# - MISTRAL_API_KEY


# In[ ]:


from langchain_community.tools.tavily_search import TavilySearchResults

tools = [TavilySearchResults(max_results=3)] # 검색 결과의 최대 개수를 3개로 설정


# In[ ]:


from langchain_mistralai import ChatMistralAI
from langgraph.prebuilt import create_react_agent # 랭그래프에서 제공하는 함수로, ReAct(Reasoning + Acting) 에이전트를 생성

# Mistral 사용
llm = ChatMistralAI(model="mistral-large-latest", temperature=0) # LLM 초기화

agent_executor = create_react_agent(llm, tools) # ReAct 에이전트 생성


# In[ ]:


agent_executor.invoke({"messages": [("user", "날씨와 아이스크림 판매량 관계는?")]}) # 에이전트 실행


# In[ ]:


import operator # 함수형 프로그래밍을 지원하기 위한 모듈
from typing import Annotated, List, Tuple
from typing_extensions import TypedDict

class PlanExecute(TypedDict): # 데이터 구조 정의
    input: str # 사용자 입력 데이터
    plan: List[str] # 작업을 수행하기 위한 단계별 계획
    past_steps: Annotated[List[Tuple], operator.add] # 과거에 수행된 작업(단계)의 기록
    response: str # 최종 결과나 응답 데이터


# In[ ]:


from pydantic import BaseModel, Field
# pydantic: 데이터를 구조화하고 유효성을 검사하는 라이브러리
# BaseModel: 데이터 모델을 정의하고, 데이터의 유효성을 검사하는 데 사용
# Field: 모델의 각 필드(속성)에 대해 추가적인 설명, 기본값, 제약 조건 등을 설정

class Plan(BaseModel):
    steps: List[str] = Field(
        description="따라야 할 다양한 단계를 정렬된 순서로 작성하세요"
    ) # 계획을 구성하는 여러 단계의 필드 정의


# In[ ]:


from langchain_core.prompts import ChatPromptTemplate

first_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """주어진 목표를 위해 간단한 단계별 계획을 세우세요. \
이 계획은 정확한 답을 도출할 수 있는 단계별 작업을 포함해야 합니다. \
마지막 단계의 결과는 최종 답이 되어야 합니다. 각 단계에 필요한 모든 정보가 포함되어야 합니다.\
답변은 한글로 알려주세요""",
        ),
        ("placeholder", "{messages}"),
    ]
) # 대화형 프롬프트 템플릿 생성

# Option 1: OpenAI 사용 (주석을 해제하고 사용)
# first_planner = first_prompt | ChatOpenAI(
#     model="gpt-4o", temperature=0
# ).with_structured_output(Plan)

# Option 2: Gemini 사용 (권장)
first_planner = first_prompt | llm.with_structured_output(Plan) # first_prompt(프롬프트 템플릿)과 Gemini 모델을 결합하여 프롬프트를 기반으로 응답을 생성


# In[ ]:


first_planner.invoke(
    {
        "messages": [
            ("user", "단백질이 다이어트에 미치는 효과는?")
        ]
    }
)


# In[ ]:


from typing import Union # 타입 힌트를 정의할 때 사용

class Response(BaseModel): # 데이터 모델 정의
    """사용자에게 응답하세요"""
    response: str # 사용자에게 전달할 최종 응답(문자열)

class Act(BaseModel):
    """수행할 작업"""

    action: Union[Response, Plan] = Field(
        description="사용자에게 응답하려면, 'Response'을 사용하세요."
        "답을 얻기 위해 도구를 추가로 사용해야 한다면, 'Plan'을 사용하세요."
    ) # 재 작업 상태를 나타내며, 사용자 응답 또는 새로운 계획 중 하나를 선택.

edited_prompt = ChatPromptTemplate.from_template(
    """주어진 목표를 위해 간단한 단계별 계획을 세우세요.\
이 계획은 정확한 답을 도출할 수 있는 개별 작업이 포함되어야 합니다. \
마지막 단계의 결과는 최종 답이어야 합니다. 각 단계에 필요한 모든 정보가 포함하도록 하세요..

당신의 목표는 이것입니다:
{input}

당신의 계획은 이것입니다:
{plan}

당신은 현재 다음의 단계를 완료했습니다:
{past_steps}

계획을 업데이트하세요. 더 이상 필요한 단계가 없고 사용자에게 응답할 수 있다면, 바로 응답하고. 그렇지 않다면, 계획을 재작성하세요. """
) # 프롬프트 템플릿 정의

# Option 1: OpenAI 사용 (주석을 해제하고 사용)
# edited_planner = edited_prompt | ChatOpenAI(
#     model="gpt-4o", temperature=0
# ).with_structured_output(Act)

# Option 2: Gemini 사용 (권장)
edited_planner = edited_prompt | llm.with_structured_output(Act) # 에이전트 생성하되 모델의 출력 결과를 Act 데이터 모델의 형식에 맞게 반환


# In[ ]:


from typing import Literal # 특정 값 집합으로 타입을 제한하는 타입 힌트
from langgraph.graph import END # 랭그래프에서 워크플로우 종료를 나타내는 상수

async def execute_step(state: PlanExecute): # 계획의 첫 번째 단계를 실행하고 결과를 저장하는 함수 정의
    plan = state["plan"]
    plan_str = "\n".join(f"{i+1}. {step}" for i, step in enumerate(plan))
    task = plan[0]
    task_formatted = f"""다음 계획에 대해:
{plan_str}\n\n당신은 단계를 실행하는 임무를 맡았습니다. {1}, {task}."""
    agent_response = await agent_executor.ainvoke(
        {"messages": [("user", task_formatted)]}
    )
    return {
        "past_steps": [(task, agent_response["messages"][-1].content)],
    }


async def first_plan_step(state: PlanExecute): # 사용자 입력에 기반하여 새로운 단계별 계획을 생성하는 함수 정의
    plan = await first_planner.ainvoke({"messages": [("user", state["input"])]})
    return {"plan": plan.steps}


async def edited_plan_step(state: PlanExecute): # 현재 상태를 기반으로 계획을 업데이트하거나 응답 생성하는 함수 정의
    output = await edited_planner.ainvoke(state)
    if isinstance(output.action, Response):
        return {"response": output.action.response}
    else:
        return {"plan": output.action.steps}


def should_end(state: PlanExecute): # 워크플로우 종료 여부를 결정하는 함수 정의
    if "response" in state and state["response"]:
        return END
    else:
        return "agent"


# In[ ]:


from langgraph.graph import StateGraph, START # START는 워크플로우의 시작 상태를 나타내는 상수입니다

workflow = StateGraph(PlanExecute) # 워크플로우 정의

workflow.add_node("planner", first_plan_step) # 노드 추가, plan_step 함수를 실행하여 사용자 입력을 기반으로 계획 생성
workflow.add_node("agent", execute_step) # 노드 추가, execute_step 함수를 실행하여 계획의 단계를 실행하고 결과 기록
workflow.add_node("replan", edited_plan_step) # 노드 추가, replan_step 함수를 실행하여 계획을 업데이트하거나 응답 생성.
workflow.add_edge(START, "planner") # 워크플로우가 시작되면 "planner" 노드로 이동하여 계획 생성
workflow.add_edge("planner", "agent") # 계획 생성 후, "agent" 노드로 이동하여 첫 번째 단계를 실행
workflow.add_edge("agent", "replan") # 단계를 실행한 후, "replan" 노드로 이동하여 계획 업데이트 또는 응답 생성

workflow.add_conditional_edges(
    "replan",
    should_end,
    ["agent", END],
) # "replan" 노드에서 조건에 따라 다음 상태를 결정

graph = workflow.compile() # 정의된 워크플로우를 실행 가능한 형태로 변환


# In[ ]:


from IPython.display import Image, display

display(Image(graph.get_graph(xray=True).draw_mermaid_png())) # 워크플로우 가시화


# In[ ]:


config = {"recursion_limit": 10} # 최대 10번의 워크플로우의 재귀 호출 허용
inputs = {"input": "일본 온천 여행하기 좋은 계절은?"}
async for event in graph.astream(inputs, config=config): # 워크플로우를 비동기적으로 실행
    for k, v in event.items(): # 워크플로우의 현재 상태("planner", "agent", "replan") 및 결과를 나타내는 딕셔너리
        if k != "__end__": # 상태가 "__end__"이 아닐 경우, 출력 데이터를 콘솔에 출력
            print(v)

