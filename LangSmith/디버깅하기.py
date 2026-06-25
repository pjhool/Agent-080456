
# coding: utf-8

# In[ ]:


get_ipython().system('pip install langchain langsmith langchainhub langchain_mistralai tiktoken pandas duckduckgo-search langchain_community python-dotenv "httpx==0.27.2"')


# In[ ]:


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
# - MISTRAL_API_KEY


# In[ ]:


from langsmith import Client
client = Client()


# In[ ]:


from langchain_classic.agents import AgentExecutor, create_react_agent
from langchain_community.tools import DuckDuckGoSearchResults
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import PromptTemplate

# Mistral 사용
llm = ChatMistralAI(
    model="mistral-large-latest",
    temperature=0,
)

tools = [
    DuckDuckGoSearchResults(
        name="duck_duck_go"
    ),
]  # DuckDuckGo 검색 결과를 가져오는 도구 정의

template = '''가능한 최선의 답변을 제공하되, 다음 도구들을 사용하세요:

{tools}

다음 형식을 사용하세요.
Question: 당신이 답변해야할 질문
Thought: 무엇을 해야 할지 생각합니다
Action: 작업을 실행하기 위해 취해야 할 행동으로, [{tool_names}] 중 하나여야 합니다
Action Input: 행동에 대한 입력 값
Observation: 작업의 결과
...(이 "Thought/Action/Action Input/Observation"이 N번 반복될 수 있습니다)
Thought: 이제 최종 답변을 알았습니다
Final Answer: 원래 입력된 질문에 대한 최종 답변

Question: {input}
Thought:{agent_scratchpad}'''  # ReAct 프롬프트 형식을 정의합니다. 에이전트가 문제를 해결하는 데 사용하는 작업 흐름을 구조화

prompt = PromptTemplate.from_template(template)

search_agent = create_react_agent(llm, tools, prompt)
agent_executor = AgentExecutor(
    agent=search_agent,
    tools=tools,
    verbose=True,
    handle_parsing_errors=True,
    return_intermediate_steps=True,
)  # ReAct 에이전트를 생성


# In[ ]:


response = agent_executor.invoke({"input": "LLM과 Agent의 관계는?"})  # 에이전트 실행하여 답변 생성
print(response)

