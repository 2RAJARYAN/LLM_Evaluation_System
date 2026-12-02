from . import tools as t1
from .prompts import system_agent_prompt
from langchain_ollama import ChatOllama
from .tools import collecting_info
from langchain.agents import create_agent
from langchain.messages import HumanMessage
from .objects import Answer


llm=ChatOllama(model="llama3.1:latest",
               temperature=0,
               validate_model_on_init=True)

agent=create_agent(model=llm,
                   tools=[collecting_info],
                   system_prompt=system_agent_prompt,
                   response_format=Answer,
                   )

llm_structured = llm.with_structured_output(Answer)


def ask(question) -> dict:

    # Reset previous retrieved context
    t1.last_retrieved_context = []

    # Step 1: Run the agent
    result = agent.invoke({
        "messages": [HumanMessage(content=question)]
    })

    # Step 2: Get final response from agent
    final_answer = result["messages"][-1].content

    # Step 3: Get actual retrieved PDF chunks
    retrieved_context = t1.last_retrieved_context

    # Step 4: Generate structured output
    structured_response = llm_structured.invoke(
        f"""
        Convert the following information into the required schema.

        Question: {question}

        Answer: {final_answer}

        Retrieved PDF context:
        {retrieved_context}

        Important:
        - Preserve the meaning of the answer.
        - Use only the supplied retrieved context.
        - Put the original retrieved chunks in the context field.
        """
    )

    return {
        "answer": structured_response.answer,
        "context": retrieved_context
    }

print(ask("what is the diet of Penguins"))
