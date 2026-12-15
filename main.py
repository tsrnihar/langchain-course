from dotenv import load_dotenv

load_dotenv()

from langchain_core.tools import tool
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain.messages import HumanMessage
from tavily import TavilyClient
from pydantic import BaseModel,Field
from typing import List

class Source(BaseModel):
    url:str = Field(description="the url associated with the source where llm gathered information")

class Response(BaseModel):
    answer:str = Field(description="the summarized answer by the llm")
    sources:List[Source] = Field(description="list of urls",
                                 default_factory=list)


tavily_client = TavilyClient()

@tool
def search(query:str):
    """
    This tool searches the internet and provides the results

    query: a consie specifuc search query, like you would type in a search engine
    return: a list of results
    """
    print("Searching for weather")
    print(f"This is the query {query}")

    return tavily_client.search(query=query)

llm = ChatOpenAI(model="gpt-6-luna")
weather_agent = create_agent(model=llm,tools=[search],response_format=Response)

msg = {"messages":HumanMessage("can you list top job openings for AI engineer in hyderabad on linkedin")}


def main():
    print("Hello from langchain-course!")
    response = weather_agent.invoke(input=msg)
    print(f"This is the response {response}")


if __name__ == "__main__":
    main()
