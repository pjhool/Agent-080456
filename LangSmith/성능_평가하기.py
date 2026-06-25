
# coding: utf-8

# In[1]:


get_ipython().system('pip install langchain_mistralai langgraph langsmith langchain_community python-dotenv "httpx==0.27.2"')


# In[2]:


import os
from dotenv import load_dotenv

# .env 파일에서 환경 변수 로드
load_dotenv()

from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langsmith import Client

# API 키는 .env 파일에서 자동으로 로드됩니다
# .env 파일에 다음 키를 설정하세요:
# - LANGCHAIN_API_KEY
# - LANGCHAIN_TRACING_V2=true
# - LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
# - MISTRAL_API_KEY


# In[4]:


prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "당신은 질문에 답변하는 봇입니다"),
        ("user", "Question:{question}\nContext:{context}")
    ]
) # 대화형 템플릿 정의


# In[5]:


# Mistral 사용
model = ChatMistralAI(model="mistral-large-latest", temperature=0)

output_parser = StrOutputParser() # 출력을 파싱(구문 분석)하여 특정 형식으로 변환
chain = prompt | model | output_parser  # 프롬프트 → 모델 → 출력 파서로 이어지는 작업 흐름을 정의


# In[6]:


question = ["AI Agent란?", "AI Agent의 역할은?", "AI Agent 사용 방법은?"]
context = "" # 질문과 관련된 추가 정보를 제공하기 위한 변수로 공란("")로 두었기 때문에 특정 맥락 정보가 없는 상태를 나타냅니다


# In[ ]:


for q in question: # question 리스트에 포함된 질문들을 순회하며 하나씩 처리
    print(chain.invoke({"question": q, "context": context})) # 입력 데이터(질의)를 처리
    print("\n")


# In[ ]:


correct_answers = (
"AI Agent란 인공지능 시스템에서 자율적으로 특정 작업을 수행할 수 있는 소프트웨어 엔티티를 의미합니다. AI 에이전트는 주어진 환경에서 다양한 입력을 받아들이고, 이러한 입력을 바탕으로 특정 목표를 달성하기 위해 행동을 결정하고 실행합니다. 이러한 에이전트는 머신러닝 알고리즘, 특히 강화학습을 통해 환경과의 상호작용에서 학습할 수 있습니다. AI 에이전트는 다음과 같은 특성을 가질 수 있습니다: 1. **자율성**: 인간의 개입 없이 스스로 결정을 내리고 행동할 수 있습니다. 2. **적응성**: 환경의 변화에 따라 행동 방식을 조정할 수 있습니다. 3. **상호작용성**: 주어진 환경이나 다른 에이전트와 상호작용할 수 있습니다. 4. **목표 지향성**: 특정 목표를 달성하기 위해 설계됩니다. AI 에이전트는 다양한 분야에서 사용될 수 있으며, 예를 들어 자동화된 고객 서비스, 게임에서의 NPC(Non-Player Character), 로봇 공학, 자율 주행 차량 등이 포함됩니다.",
"AI 에이전트의 역할은 다양한 분야와 상황에서 다양하게 적용될 수 있습니다. 일반적인 AI 에이전트의 역할은 다음과 같습니다: 1. **자동화**: 반복적이거나 시간이 많이 소요되는 작업을 자동화하여 인간의 시간을 절약합니다. 예를 들어, 데이터 입력, 일정 관리, 고객 서비스 등에서 사용됩니다. 2. **정보 처리 및 분석**: 대량의 데이터를 빠르게 처리하고 분석하여 유용한 인사이트를 제공합니다. 이는 비즈니스 인텔리전스, 의료 진단, 금융 분석 등에서 활용됩니다. 3. **의사 결정 지원**: 복잡한 문제에 대한 최적의 결정을 내리는 데 도움을 줍니다. 예를 들어, 추천 시스템, 투자 전략, 물류 최적화에 사용됩니다. 4. **자연어 처리**: 인간의 언어를 이해하고 처리하여 대화형 인터페이스를 제공합니다. 챗봇, 가상 비서, 번역 서비스 등이 이에 해당합니다. 5. **예측 및 예보**: 기계 학습 알고리즘을 사용하여 미래의 트렌드나 이벤트를 예측합니다. 이는 날씨 예보, 시장 예측, 수요 예측에 사용됩니다. 6. **문제 해결**: 복잡한 문제를 해결하기 위한 솔루션을 개발합니다. 이는 로봇 공학, 게임 AI, 최적화 문제 해결에서 활용됩니다. 이러한 역할들은 AI 에이전트가 특정 도메인에 맞춰 조정될 수 있으며, 기술의 발전에 따라 그 범위와 능력은 계속해서 확장되고 있습니다.",
"AI 에이전트를 사용하는 방법은 주로 사용하려는 에이전트의 종류와 목적에 따라 다릅니다. 그러나 일반적으로 AI 에이전트를 사용하는 기본적인 단계는 다음과 같습니다: 1. **목적 정의**: AI 에이전트를 사용하여 해결하려는 문제나 달성하려는 목표를 명확히 정의합니다. 예를 들어, 고객 서비스 자동화, 데이터 분석, 개인 비서 역할 등이 있을 수 있습니다. 2. **적절한 AI 에이전트 선택**: 다양한 AI 플랫폼과 도구가 있습니다. Google Assistant, Amazon Alexa, Microsoft Azure Bot, IBM Watson 등 다양한 에이전트를 비교하여 목적에 맞는 것을 선택합니다. 3. **설정 및 구성**: 에이전트를 선택한 후, 자신의 필요에 맞게 설정하고 구성합니다. 이 단계에서는 주로 에이전트의 언어, 대화 흐름, 사용자 인터페이스 등을 설정합니다. 4. **데이터 수집 및 학습**: 많은 AI 에이전트는 특정한 데이터 세트로 학습하여 더 나은 성능을 발휘합니다. 필요한 데이터를 수집하고, 에이전트가 학습할 수 있도록 준비합니다. 5. **통합 및 테스트**: 에이전트를 기존 시스템이나 애플리케이션과 통합합니다. 통합 후에는 다양한 시나리오를 통해 에이전트를 테스트하고, 예상치 못한 문제나 오류를 수정합니다. 6. **배포 및 모니터링**: 최종적으로 에이전트를 실제 환경에 배포합니다. 배포 후에는 성능을 지속적으로 모니터링하고, 필요에 따라 업데이트나 개선 작업을 수행합니다. 7. **피드백 및 개선**: 사용자로부터 피드백을 받아 에이전트를 개선합니다. 이는 에이전트를 더 효율적이고 사용자 친화적으로 만드는 데 도움이 됩니다. 각 단계에서 사용할 수 있는 도구와 방법은 다양하므로, 사용하려는 에이전트의 문서나 가이드를 참고하는 것이 좋습니다."
)


# In[ ]:


client = Client() # client 초기화


# In[ ]:


inputs = [
    (question[0], correct_answers[0]),
    (question[1], correct_answers[1]),
    (question[2], correct_answers[2])
] # 질문-정답 쌍 생성

dataset_name = "qanda" # 데이터셋의 이름을 지정
dataset = client.create_dataset(
    dataset_name=dataset_name, description="Questions and Answers",
) # 랭스미스 클라이언트를 사용해 새로운 데이터셋을 생성

for input_prompt, output_answer in inputs:
  client.create_example(
      inputs={"question": input_prompt},
      outputs={"answer": output_answer},
      dataset_id=dataset.id
  ) # 랭스미스 클라이언트를 사용해 데이터셋에 새로운 예제(앞에서 생성한 '질문-정답 쌍')를 추가

