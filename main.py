from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_groq import ChatGroq
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
import os

load_dotenv()

# Load all PDFs
loader = PyPDFDirectoryLoader("data/")
documents = loader.load()

# Split
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100
)
chunks = splitter.split_documents(documents)
print(f"Total chunks: {len(chunks)}")

# Embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-mpnet-base-v2"
)

vector_store = QdrantVectorStore.from_documents(
    documents=chunks,
    embedding=embeddings,
    url=os.getenv("QDRANT_URL"),
    api_key=os.getenv("QDRANT_API_KEY"),
    collection_name="pdf_docs",
    batch_size=10  
)
print("Stored in Qdrant Cloud!")

# LLM
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY")
)

# Prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a PDF assistant.
Answer ONLY based on context.
If not in context say 'I don't have that information.'
Be concise, 2-3 sentences only.

Context: {context}"""),
    ("human", "{input}")
])

# Chain
combine_chain = create_stuff_documents_chain(llm, prompt)
qa_chain = create_retrieval_chain(
    vector_store.as_retriever(search_kwargs={"k": 5}),
    combine_chain
)
print("Ready!")

# Chat Loop
while True:
    question = input("You: ")
    if question.lower() in ["exit", "q", "quit"]:
        break
    if not question.strip():
        print("Please ask a question!")
        continue

    response = qa_chain.invoke({"input": question})
    print(f"\nAssistant: {response['answer']}\n")