# import require packages
import os
from constants import openai_key
from langchain.llms import OpenAI
from langchain.chat_models import ChatOpenAI
import streamlit as st 
from langchain import PromptTemplate # Used to create custom system prompts
from langchain.chains import LLMChain  # Responsible for executing the prompt template
from langchain.chains import SequentialChain # To run chains in a sequence
from langchain.memory import ConversationBufferMemory # To store memory of previous conversations

os.environ["OPENAI_API_KEY"] = openai_key


# Streamlit Framework
st.title("Global BFIS Company Search :earth_americas:")
input_text = st.text_input("Enter the name of any Financial or Insurance Services Company")

# First Prompt Template
first_input_prompt = PromptTemplate(
    input_variables=["BFI"],
    template="If {BFI} is a Banking, Finance or Insurance Services company, give some key information about it in two paragraph. Explain its business model in the third paragraph. If it's not, please just state so without further explanationive important information."
)


#Memory
person_memory = ConversationBufferMemory(input_key="BFI", memory_key="chat_history")
dob_memory = ConversationBufferMemory(input_key="BFI", memory_key="chat_history")
descr_memory = ConversationBufferMemory(input_key="BFI", memory_key="chat_history")

# OPENAI LLMS
# llm = OpenAI(temperature=0)
llm = ChatOpenAI(model_name = "gpt-3.5-turbo-0125", temperature=0, max_tokens=300)
chain = LLMChain(llm=llm, prompt=first_input_prompt, verbose=True, output_key="person", memory=person_memory) # Asking LLMChain to run the prompt on the given input


# Second Prompt Template
second_input_prompt = PromptTemplate(
    input_variables=["BFI"],
    template="When was {BFI} founded and in which city is it headquartered."
)

chain2 = LLMChain(llm=llm, prompt=second_input_prompt, verbose=True, output_key="headquarter", memory=dob_memory)


# Third Prompt Template
third_input_prompt = PromptTemplate(
    input_variables=["person"],
    template="What are the top three competitors of {BFI}? And what differentiates each competitor with {BFI}?"
)

chain3 = LLMChain(llm=llm, prompt=third_input_prompt, verbose=True, output_key="description", memory=descr_memory)





parent_chain = SequentialChain(
    chains=[chain, chain2, chain3],
    input_variables=["BFI"],
    verbose=True
    )





if input_text:
    # Run the parent chain
    parent_chain_output = parent_chain({"BFI": input_text})
    
    # Formatting the output
    person_info = person_memory.buffer.strip().replace("Human:", "").replace("AI:", "").strip()
    # Remove redundant name at the beginning
    person_info = person_info.replace(f"{input_text}", "", 1).strip()
    dob_info = dob_memory.buffer.strip().replace("Human:", "").replace("AI:", "").strip()
    description_info = descr_memory.buffer.strip().replace("Human:", "").replace("AI:", "").strip()
    # Format the description info
    description_info = f"\n{description_info}"

    with st.expander("Company Info"):
        st.info(person_info)
    with st.expander("Company Founding & HQ"):
        st.info(dob_info)
    with st.expander("Competitor Analysis"):
        # Remove the date of birth at the beginning
        if description_info.startswith(f"{dob_info}"):
            description_info = description_info.replace(f"{dob_info} ", "", 1)
        st.info(description_info)