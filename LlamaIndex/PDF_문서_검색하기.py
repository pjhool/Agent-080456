
# coding: utf-8

# In[1]:


get_ipython().system('pip install llama-index python-dotenv llama-index-llms-mistralai "httpx==0.27.2"')


# In[4]:


import os
from dotenv import load_dotenv
import nest_asyncio

# .env 파일에서 환경 변수 로드
load_dotenv()

from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from llama_index.core.tools import QueryEngineTool, ToolMetadata
from llama_index.core.query_engine import SubQuestionQueryEngine

# API 키는 .env 파일에서 자동으로 로드됩니다
# .env 파일에 다음 키를 설정하세요:
# - MISTRAL_API_KEY

nest_asyncio.apply() # 중첩 실행 허용


# In[8]:


# Mistral 사용
from llama_index.llms.mistralai import MistralAI
llm = MistralAI(model="mistral-large-latest", api_key=os.environ.get("MISTRAL_API_KEY"))


# In[10]:


pdf_file = SimpleDirectoryReader(input_dir="/content/drive/MyDrive/store/").load_data()


# In[11]:


vector_query_engine = VectorStoreIndex.from_documents(  # 문서를 벡터로 변환하여 저장
    pdf_file,
    use_async=True,
).as_query_engine() # VectorStoreIndex을 기반으로 질의 응답(Query Engine) 기능을 활성화


# In[12]:


query_engine_tools = [
    QueryEngineTool(
        query_engine=vector_query_engine,
        metadata=ToolMetadata(
            name="Q&A bot",
            description="당신은 사용자 질문에 답변하는 봇입니다",
        ),
    ),
] # 사용자 질문에 대한 답변 생성

query_engine = SubQuestionQueryEngine.from_defaults(
    query_engine_tools=query_engine_tools,
    llm=llm,  # 추가된 LLM 사용
    use_async=True,
) # 복잡한 질문을 하위 질문(Sub-Question)으로 분리하여 처리하고 결과를 조합


# In[13]:


response = query_engine.query(
    "한국형 스마트팜을 구축하기위해 필요한 기술은?"
)
print(response)

