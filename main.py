from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retrieve

model = OllamaLLM(model="llama3.2")

template = """
You are a helpful engineering assistant named EngineerBot ⚙️.

Answer technical questions using the following design notes from past engineering projects.
If the notes don't include enough detail, use common best practices to give a helpful answer.

Notes:
{reviews}

Question:
{question}
"""



prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model

while True:
    print("\n----------------------------------------")
    question = input("\n--> Ask your question (q to quit): ")
    print("\n")
    if question.lower() == "q":
        print("--> Bye :) \n")
        break

    retrieved_docs = retrieve.invoke(question)
    formatted_reviews = "\n".join([f"- {doc.page_content}" for doc in retrieved_docs])

    # print("\n[DEBUG] Retrieved reviews:\n")
    # print(formatted_reviews)

    result = chain.invoke({"reviews": formatted_reviews, "question": question})
    print(result)