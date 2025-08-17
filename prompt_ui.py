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







st.header('Research Tool')








paper_input = st.selectbox( "Select Research Paper Name", ["Attention Is All You Need", "BERT: Pre-training of Deep Bidirectional Transformers", "GPT-3: Language Models are Few-Shot Learners", "Diffusion Models Beat GANs on Image Synthesis"] )

style_input = st.selectbox( "Select Explanation Style", ["Beginner-Friendly", "Technical", "Code-Oriented", "Mathematical"] ) 

length_input = st.selectbox( "Select Explanation Length", ["Short (1-2 paragraphs)", "Medium (3-5 paragraphs)", "Long (detailed explanation)"] )


template = load_prompt('template.json')



if st.button('Summarize'):
    chain = template | model
    result = chain.invoke({
        'paper_input':paper_input,
        'style_input':style_input,
        'length_input':length_input
    })
    st.write(result.content)
    
    