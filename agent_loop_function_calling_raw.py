from dotenv import load_dotenv
load_dotenv()

from langchain.tools import tool
from langchain_openai import ChatOpenAI
from langsmith import traceable
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage,AIMessage,SystemMessage,ToolMessage

from openai import OpenAI
import json

MAX_ITERATIONS = 10

client = OpenAI()

tools = [
    {
        "type": "function",
        "name": "get_prices",
        "strict": True,
        "description": "This function helps query the price of the different electronic products. "
        "Returns price an integer. The currency is US dollars. If price isn't there in the catalogue" 
        "we return -1",
        "parameters": {
            "type": "object",
            "properties": {
                "item": {
                    "type": "string",
                    "description": "the product whose price we would want",
                },
            },
            "required": ["item"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "apply_discount",
        "strict": True,
        "description": "We apply a discount to the original price of the product based on the discount tier and return" 
    "it rounded to the nearest integer",
        "parameters": {
            "type": "object",
            "properties": {
                "actual_price": {
                    "type": "integer",
                    "description": "the product whose price we would want",
                },
                "discount_tier": {
                    "type": "string",
                    "description": "One of the 3 three discount tiers - gold, silver, bronze.",
                },
            },
            "required": ["actual_price","discount_tier"],
            "additionalProperties": False,
        },
    },

]


def get_prices(item:str):
    """
    helps get prices of different electronics in the catalogue
    """

    products = {"laptop":1000,"mouse":50,"keyboard":100}

    if item not in products.keys():
        return -1
    
    return products[item]


def apply_discount(actual_price:int,discount_tier:str):
    """


    actual_price: the non-discounted price of the product
    discount_tier: One of the 3 three discount tiers - gold, silver, bronze. 
    """

    discounts = {"gold":0.15,"silver":0.1,"bronze":0.05}

    discounted_price = actual_price*(1-discounts[discount_tier])

    return round(discounted_price,0)

@traceable(name="lanchain raw agent loop")
def run_agent(query:str):

    tools_object = [get_prices, apply_discount]
    tool_dict = {tool.__name__:tool for tool in tools_object}

    messages = [{"role":"system", "content":
        """
        You need to return the final price of a product by selecting relevant tool and apply
        discount again by doing tool call.
        STRICTLY FOLLOW THE FOLLOWING:
        - THE price should be retrieved from the tool call. don't imagine
        - Always apply discount once you get the price 
        - If the user doesn't mention his discount tier ask what discount tier is applicable
        """
    },
    {"role": "user", "content":"What is the price of the laptop given I have gold membership"}]



    for iteration in range(1,MAX_ITERATIONS+1):

        ai_message = client.responses.create(
    model="gpt-6-luna",
    tools=tools,
    input=messages,
    reasoning={"effort":"none"}
)

        tool_considered = ai_message.output

        if ai_message.output_text:
            print(f"This is the final AI message: {ai_message.output_text}")
            return ai_message.output_text

        #Forcing only the first tool call to be executed
        first_tool_call = tool_considered[0]
        tool_name = first_tool_call.name
        arguments = json.loads(first_tool_call.arguments)
        tool_call_id = first_tool_call.call_id

        print(f"{iteration}: This is the tool invoked {tool_name} with these argument {arguments}")

        tool_to_invoke = tool_dict[tool_name]
        observation = tool_to_invoke(**arguments)

        print(f"{iteration}: The tool returned this value {observation}")

        # if not isinstance(ai_message, AIMessage):
        #     raise TypeError(f"Expected AI message got {type(ai_message).__name__}")

        #append the ai_message as well as the Tool observation        
        messages += ai_message.output

        #appending the observation
        messages.append({
            "type": "function_call_output",
            "call_id": tool_call_id,
            "output": str(observation)
        })



    return ai_message


def main():
    print("Hello from langchain-course!")
    ai_message = run_agent("What is the price of the laptop given I have gold membership")
    print(ai_message)

if __name__ == "__main__":
    main()

