#import all the necessary libraries and modules
import os
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_classic.chains import RetrievalQA
from langchain_groq import ChatGroq

from dotenv import load_dotenv

load_dotenv()

#configure the path from where the vector DB will be queried
vector_db_path = "/Users/harshwardhanbhangale/Documents/DSA_Practice_new/FAANG150/PythonProjects/RAG_pipeline/vector_db"
collection_name = "my_collection"

#load the embedding model
embedding = HuggingFaceEmbeddings()


#Initialize the llm
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.2,
)


vector_store = Chroma(
    collection_name=collection_name,
    embedding_function=embedding,
    persist_directory=vector_db_path
)

retriever = vector_store.as_retriever()

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    return_source_documents=True,
    chain_type="stuff"
)


query = "What does the document say about Harshwardhan? what is his strong suite of skills? based on the documents will you give him an admit in SJSU,TAMU, VT and ASU for MS in CS or CMPE programs? give a definite answer not a diplomatic one."
response = qa_chain.invoke({"query":query})

print(response["result"])
print("-"*80)
for source in response["source_documents"]:
    print(source.metadata["source"])
