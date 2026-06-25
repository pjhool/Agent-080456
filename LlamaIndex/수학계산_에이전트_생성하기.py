
# coding: utf-8

# In[1]:


get_ipython().system('pip install llama-index langchain_community llama-index-llms-mistralai python-dotenv "httpx==0.27.2"')


# In[2]:


import os
from dotenv import load_dotenv

# .env 파일에서 환경 변수 로드
load_dotenv()

# API 키는 .env 파일에서 자동으로 로드됩니다
# .env 파일에 다음 키를 설정하세요:
# - MISTRAL_API_KEY


# In[3]:


from llama_index.core.tools import FunctionTool

# 주피터 노트북 환경에서 비동기 코드를 실행할 때 발생하는 이벤트 루프 중첩 문제를 방지
# 비동기 코드란 작업을 병렬로 처리할 수 있는 방법을 의미합니다
import nest_asyncio
nest_asyncio.apply()

def multiply(a: int, b: int) -> int:
    return a * b

multiply_tool = FunctionTool.from_defaults(fn=multiply) # multiply 함수를 곱하기 도구로 등록

def divide(a: int, b: int) -> int:
    return a / b

divide_tool = FunctionTool.from_defaults(fn=divide) # divide 함수를 나누기 도구로 등록
tools = [multiply_tool, divide_tool] # 등록된 도구들을 리스트로 관리


# In[4]:


from llama_index.core.agent import ReActAgent
from llama_index.llms.mistralai import MistralAI

# Mistral 사용
llm = MistralAI(model="mistral-large-latest", api_key=os.environ.get("MISTRAL_API_KEY"))

agent = ReActAgent.from_tools(tools, llm=llm, verbose=True) # 도구와 LLM을 결합하여 에이전트를 생성

response = agent.chat("(121 * 12) / 4 결과는?") # 에이전트에 질문
print(f"Final Response: {response}")

