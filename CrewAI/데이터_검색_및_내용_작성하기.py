
# coding: utf-8

# In[1]:


#get_ipython().system("pip install 'crewai[tools]' python-dotenv")
# [tools] 옵션은 CrewAI에서 제공하는 추가적인 도구(plugins) 및 확장 기능을 설치합니다


# In[2]:


import os
from dotenv import load_dotenv

# .env 파일에서 환경 변수 로드
load_dotenv()

# API 키는 .env 파일에서 자동으로 로드됩니다
# .env 파일에 다음 키를 설정하세요:
# - MISTRAL_API_KEY
# - SERPER_API_KEY (검색 기능 사용 시)
os.environ["SERPER_API_KEY"] = "" #serper 키 입력


# In[3]:


from crewai import Agent, LLM
from crewai_tools import SerperDevTool

llm = LLM(
    model="mistral/mistral-large-latest",
    api_key=os.environ.get("MISTRAL_API_KEY")
)

search_tool = SerperDevTool() # 구글 검색 API를 활용해 정보를 검색하는 기능을 제공

searching = Agent(
  role='Searching',
  goal='{topic}에 대한 적절한 내용을 찾아주세요',
  verbose=True,
  memory=True,
  backstory=(
    "당신은 주제에 대한 검색에 최적화되어 있습니다."
  ),
  tools=[search_tool],
  allow_delegation=True, # 다른 에이전트에게 작업을 위임할 수 있도록 허용
  llm=llm
) # searching 에이전트

answer = Agent(
  role='Writing',
  goal='{topic}에 대한 내용을 설명하세요',
  verbose=True,
  memory=True,
  backstory=(
    "간결하면서도 명확하게 작성하세요."
  ),
  tools=[search_tool], # answer도 검색 도구를 사용할 수 있음
  allow_delegation=False,
  llm=llm
) # answer 에이전트


# In[5]:


from crewai import Task # CrewAI에서 특정 작업을 정의하고 실행하는 데 사용되는 클래스

search_task = Task(
  description=(
    "{topic}에서 주목할 만한 키워드를 파악하세요. 장점과 단점을 식별하고 전반적인 관점으로 분석하세요."
  ),
  expected_output='{topic}에 검색 결과를 3문단 분량으로 정리하세요.',
  tools=[search_tool],
  agent=searching,
) # 첫번째 작업, searching 에이전트를 사용하여 {topic}에 대한 검색 결과를 작성

answer_task = Task(
  description=(
    "{topic}에 대한 통찰력 있는 기사를 작성하세요. 최신 동향과 그것의 파급력을 중점적으로 다루세요."
  ),
  expected_output='{topic}에 관한 4문단짜리 기사로, 마크다운 형식으로 작성하세요.',
  tools=[search_tool],
  agent=answer,
  async_execution=False,
  output_file='/content/new-blog-post.md' # 결과를 /content/new-blog-post.md 파일에 저장
) # 두번째 작업, answer 에이전트를 사용하여 {topic}에 대한 기사를 작성


# In[6]:


from crewai import Crew, Process
crew = Crew( # Crew 객체 설정
  agents=[searching, answer], # Crew 객체에 포함된 에이전트 리스트
  tasks=[search_task, answer_task], # Crew 객체에 포함된 작업 리스트
  process=Process.sequential, # 작업을 순차적으로 실행
  memory=True, # 대화 기록을 메모리에 저장하여 재사용
  cache=True,
  max_rpm=100,
  share_crew=True
)


# In[7]:


result = crew.kickoff(inputs={'topic': 'AI 에이전트가 AI 산업에 미치는 영향은?'}) # Crew 객체에 정의된 작업과 에이전트를 실행
print(result)

