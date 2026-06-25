
# coding: utf-8

# In[1]:


#get_ipython().system('pip install autogen python-dotenv "httpx==0.27.2"')


# In[2]:


import autogen
from autogen import AssistantAgent, UserProxyAgent
import os
from dotenv import load_dotenv

# .env 파일에서 환경 변수 로드
load_dotenv()

# Mistral API 키는 .env 파일에서 자동으로 로드됩니다
# .env 파일에 MISTRAL_API_KEY를 설정하세요

llm_config = {
    "model": "mistral-large-latest",
    "api_key": os.environ.get("MISTRAL_API_KEY"),
    "base_url": "https://api.mistral.ai/v1",
    "api_type": "openai"
}


# In[3]:


assistant = AssistantAgent("assistant", llm_config=llm_config) # AssistantAgent를 생성

# UserProxyAgent를 생성
proxy = UserProxyAgent(
    "proxy", code_execution_config={"executor": autogen.coding.LocalCommandLineCodeExecutor(work_dir="coding")}
) #autogen.coding.LocalCommandLineCodeExecutor: AutoGen 프레임워크에서 제공하는 코드 실행을 담당하는 컴포넌트


# In[4]:


proxy.initiate_chat(
    assistant,
    message="1부터 10000까지 소수의 개수를 세는 코드를 알려줘.",
) # proxy 객체를 사용하여 assistant 에이전트와의 대화를 시작합니다

