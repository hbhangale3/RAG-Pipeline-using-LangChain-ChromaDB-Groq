#importing the necessary packages
from langchain_community.document_loaders import DirectoryLoader, UnstructuredFileLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import nltk
import ssl
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

nltk.download("punkt_tab")
#above to solve SSL related error while downloading the nltk punkt tokenizer model

#Configuring paths where the vector db will be stores and from where the vector DB will geth the docs
docs_dir_path = "/Users/harshwardhanbhangale/Documents/DSA_Practice_new/FAANG150/PythonProjects/RAG_pipeline/docs"
vector_db_path = "/Users/harshwardhanbhangale/Documents/DSA_Practice_new/FAANG150/PythonProjects/RAG_pipeline/vector_db"
collection_name = "my_collection"


#load the embedding model
embedding = HuggingFaceEmbeddings()
#you can provide a specific model or it will take a default one automatically.

#give the location of directory from where the documents will be ingested
loader = DirectoryLoader(
    path=docs_dir_path,
    glob="**/*",  # Load all files in the directory and subdirectories
    loader_cls=UnstructuredFileLoader
)


#load the documents
documents = loader.load()


#split the documents into chunks
text_splitter = CharacterTextSplitter(chunk_size=2000, chunk_overlap=500)

text_chunks = text_splitter.split_documents(documents)

print(len(text_chunks))

#Create the vector DB and store the documents in the vector DB, in this stage we pass the embedding model to the vectorDB so that the vector DB can use the embedding model to convert the documents into vectors and store them in the vector DB
vector_store = Chroma.from_documents(
    documents=text_chunks,
    embedding=embedding,
    collection_name=collection_name,
    persist_directory=vector_db_path
)


