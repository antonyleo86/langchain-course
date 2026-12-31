import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama





load_dotenv(Path(__file__).with_name(".env"))

openai_api_key = os.getenv("OPENAI_API_KEY") or os.getenv("OPEN_API_KEY")
if openai_api_key:
    os.environ["OPENAI_API_KEY"] = openai_api_key


def main():
    print("Hello from langchain-course!")
    topic = """
    The Indian Premier League (IPL) is a professional Twenty20 (T20) cricket league in India, organised by the Board of Control for Cricket in India (BCCI).[1] Founded in 2007, it features ten city-based franchise teams.[2] The IPL is widely regarded as the world's most commercially successful cricket league. It is the 12th richest sporting league in the world by revenue, and the second-richest sporting league in the world by revenue per-match. It is held annually between March and May. It has an exclusive window in the Future Tours Programme of the International Cricket Council, resulting in fewer international tours occurring during the seasons.[3] It is also the most viewed Indian sports event, as per the Broadcast Audience Research Council.[4][5]

In 2010, the IPL became the first sporting event to broadcast live on YouTube.[6][7] In 2014, it ranked sixth in attendance among all sports leagues.[8] Inspired by the success of the IPL, other Indian sports leagues have been established.[a][11][12] In 2023, the league sold its media rights for the next four seasons for US$6.4 billion to Viacom18 and Star Sports,[13] which meant that each IPL match was valued at $13.4 million.[14] As of 2026, there have been 19 seasons of the tournament. The current champions are the Royal Challengers Bengaluru, who won the 2026 season after defeating the Gujarat Titans in the final.

A women's edition of the Indian Premier League, known as the Women's Premier League, was established in 2022 and had its inaugural season in 2023.[15][16]
History
Background

In April 2007, Essel Group launched the Indian Cricket League (ICL) in partnership with IL&FS.[17][18] The ICL was not recognized by the Board of Control for Cricket in India (BCCI) or the International Cricket Council (ICC). Moreover, the BCCI was unhappy about its committee members joining the ICL executive board.[19][20] In response, the BCCI increased the prize money for its domestic tournaments and imposed lifetime bans on players who joined the ICL, which it considered a rebel league.[21][22]
Foundation

On 13 September 2007, as the 2007 ICC World Twenty20 began, the BCCI launched the Indian Premier League, an annual franchise-based Twenty20 cricket competition.[23] The inaugural season was scheduled to start in April 2008, commencing with a "high-profile ceremony" in New Delhi. BCCI vice-president Lalit Modi, who led the IPL initiative, provided details of the tournament, including its format, prize money, franchise revenue system, and squad composition rules. The league, to be managed by a seven-person governing council, would also serve as the qualifying mechanism for that year's Champions League Twenty20.[23][24]

To determine team ownership, an auction for the franchises was held on 24 January 2008. The reserve prices for the eight franchises totalled $400 million,[22] but the auction ultimately raised $723.59 million.[25] The league officially commenced in April 2008, featuring Chennai Super Kings (CSK), Mumbai Indians (MI), Delhi Daredevils (DD), Kings XI Punjab (KXIP), Deccan Chargers (DC), Rajasthan Royals (RR), Kolkata Knight Riders (KKR), and Royal Challengers Bangalore (RCB).[26]

In 2009, the BCCI and other national boards offered amnesty to rival ICL's players and officials, provided they terminated their contracts. The resulting player exodus and financial difficulties forced ICL to shut down later that year.[27][28][29]
    """
    summary_template = """
    given the information {topic} about a topic I want you to create:
    1. A short summary
    2. two interesting facts about topic
    """

    summary_prompt_template = PromptTemplate(
        input_variables=["topic"], template=summary_template
    )

    '''
    llm = ChatOllama(temperature=0, model="gemma3:270m")
    '''
    llm = ChatOpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        api_key=openai_api_key,
    )
    chain = summary_prompt_template | llm

    response = chain.invoke(input={"topic": topic})
    print(response.content)
    print(response.response_metadata)



if __name__ == "__main__":
    main()
