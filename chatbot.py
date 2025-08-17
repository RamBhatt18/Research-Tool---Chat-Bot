
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage


from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
import os
import streamlit as st

from langchain_core.prompts import PromptTemplate,load_prompt


# Make sure your Hugging Face token is set
# Either export as env variable: set HF_API_TOKEN=your_token
# Or directly in code:
os.environ["HUGGINGFACEHUB_API_TOKEN"] = ""

# Step 1: Create HuggingFaceEndpoint LLM
llm = HuggingFaceEndpoint(
    repo_id="mistralai/Mistral-7B-Instruct-v0.2",
    temperature=0.7,
    max_new_tokens=256,
) 

# Step 2: Wrap with ChatHuggingFace
model = ChatHuggingFace(llm=llm)


chat_history = [
    SystemMessage(content='You are a helpful AI assistant')
]

while True:
    user_input = input('You: ')
    chat_history.append(HumanMessage(content=user_input))
    if user_input == 'exit':
        break
    result = model.invoke(chat_history)
    chat_history.append(AIMessage(content=result.content))
    print("AI: ",result.content)

print(chat_history)