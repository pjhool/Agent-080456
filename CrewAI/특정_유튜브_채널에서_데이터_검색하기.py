
# coding: utf-8

# In[1]:


get_ipython().system("pip install 'crewai[tools]' python-dotenv")


# In[2]:


import os
from dotenv import load_dotenv

# .env 파일에서 환경 변수 로드
load_dotenv()

# API 키는 .env 파일에서 자동으로 로드됩니다
# .env 파일에 MISTRAL_API_KEY를 설정하세요


# In[3]:


from crewai_tools import YoutubeChannelSearchTool
# 특정 유튜브 채널에서 데이터 검색하기.
yt_tool = YoutubeChannelSearchTool(youtube_channel_handle='@AI-km1yn')


# In[5]:


from crewai import Agent, LLM

llm = LLM(
    model="mistral/mistral-large-latest",
    api_key=os.environ.get("MISTRAL_API_KEY")
)

searching = Agent(
	role='YouTube 비디오에서 전문가 수준의 콘텐츠를 연구',
	goal='{topic}와 관련된 유튜브 비디오의 모든 콘텐츠를 검색하세요.',
	verbose=True,
	memory=True,
	backstory=(
    	'인공지능에 관한 유튜브 비디오를 이해하고 파악하는데 전문가.'
    	'머신러닝(Machine Learning), 딥러닝(Deep Learning), 생성형 AI(Generative AI)에 관한 유튜브 비디오를 이해하고 분석하며, 관련 콘텐츠를 제공하는 전문가.'
	),
	tool = [yt_tool],
	allow_delegation=True,
	llm=llm
) # searching 에이전트, 유튜브에서 도메인 전문가 수준의 콘텐츠를 검색하고 분석합니다.

answer = Agent(
	role='기사 작성자',
	goal='유튜브 비디오 주제: {topic}에 대한 체계적이고 유익한 기사를 작성하세요.',
	verbose=True,
	memory=True,
	backstory=(
    	'복잡한 기술적인 내용을 명확히 이해하고 체계적으로 답변을 작성하세요.'
	),
	tool = [yt_tool],
	allow_delegation=False,
	llm=llm
) # answer 에이전트, searching 에이전트가 수집한 정보를 바탕으로 기사를 작성합니다.


# In[6]:


from crewai import Task
search_task = Task(
	description=(
    	"YouTube 비디오 {topic}을 검색하세요."
    	"채널에서 비디오에 대한 전문적이고 자세한 콘텐츠나 정보를 가져오세요."
	),
	expected_output='{topic}을 주제로 검색한 내용을 4단락으로 정라하세요.', # 작업의 예상 결과
	tools = [yt_tool],
	agent=searching
) # search_task는 주어진 {topic}과 관련된 유튜브 데이터를 수집하고 분석합니다.

answer_task = Task(
	description=(
    	"YouTube 채널의 비디오에서 {topic}에 대한 기사를 작성하세요."
	),
	expected_output='YouTube 채널의 내용을 요약하고, YouTube 채널 비디오를 바탕으로 {topic}에 대한 자세하고 체계적인 기사를 작성하세요.',
	tools = [yt_tool],
	agent=answer,
	async_execution=False,
	output_file='/content/new-article.md'
) # answer_task는 search_task에서 수집된 정보를 바탕으로 {topic}에 대한 기사를 작성합니다


# In[7]:


from crewai import Crew,Process
crew = Crew( # Crew 객체 생성
	agents=[searching, answer],
	tasks=[search_task, answer_task],
	process=Process.sequential,
	memory=True,
	cache=True,
	max_rpm=100,
	share_crew=True
)

result = crew.kickoff(inputs={'topic': 'AI Agent가 무엇인가요?'}) # 작업 실행
print(result)

