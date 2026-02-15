from langchain_openai import ChatOpenAI
from langchain_classic.chains import RetrievalQA

def build_rag_chain(retriever):

    llm = ChatOpenAI(
        model="gpt-5-nano",
        temperature=0
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff",
        return_source_documents=True
    )

    return qa_chain
