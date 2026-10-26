from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda
from langchain_core.output_parsers import StrOutputParser

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

def get_conversational_chain(retriever):
    # Initialize Groq LLM
    llm = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0.3
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", 
         "You are an expert conversational AI assistant analyzing a YouTube video transcript.\n"
         "Answer user questions accurately using ONLY the transcript excerpts provided below.\n"
         "If the answer cannot be found in the context, clearly state that the transcript does not provide this information.\n\n"
         "--- Context Excerpts ---\n{context}"
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}")
    ])

    chain = (
        {
            "context": (lambda x: x["question"]) | retriever | RunnableLambda(format_docs),
            "question": lambda x: x["question"],
            "chat_history": lambda x: x["chat_history"]
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain