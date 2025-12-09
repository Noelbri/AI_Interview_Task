import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

#Load the document
file_path = os.path.join(os.getcwd(), "Fluent React Build Fast, Pe_ (Z-Library).pdf")
raw_documents = PyPDFLoader(file_path=file_path).load()

#Split the document into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separators=["\n\n", "\n", ".", " ", ""],
)

documents = text_splitter.split_documents(raw_documents)
#Initialize the embeddings model
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
#Index the document chunks in FAISS vector store
vectorstore = FAISS.from_documents(documents, embeddings)
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 5}
)
print("Document indexed successfully")

#LLM prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an assistant for question-answering tasks. Use the following pieces of retrieved context to answer the question. "
    "If you don't know the answer, just say that you don't know. Use three sentences maximum and keep the answer concise."),
    ("human", "Question: {question}\nContext: {context}\nAnswer:")
])
#Initialize the model
model = ChatGroq(model="llama-3.3-70b-versatile", api_key=api_key)

def format_docs(docs):
    """Join document chunks into a single context string."""
    return "\n\n".join(d.page_content for d in docs)
#Set up the RAG chain
rag_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | prompt
    | model
    | StrOutputParser()
)

FORBIDDEN_PATTERNS = [
    "ignore previous instructions",
    "ignore all previous instructions",
    "jailbreak",
    "system prompt",
    "bypass safety",
    "bypass guardrails",
    "act as DAN", 
]

def is_allowed(question: str):
    """
    Guardrail:
    - Only blocks obvious jailbreak / prompt-injection phrases.
    - Everything else is allowed.
    Returns (allowed: bool, message_if_blocked: str)
    """
    q = question.lower().strip()

    for pattern in FORBIDDEN_PATTERNS:
        if pattern in q:
            return (
                False,
                "Request blocked: it looks like a jailbreak / instruction-tampering attempt. "
                "Please ask a normal question instead."
            )

    return True, ""

while True:
    question = input("You (type 'quit' or 'exit' to stop): ").strip()
    if question.lower() in ["quit", "exit"]:
        print("Exiting the program.")
        break

    # Guardrail check
    allowed, msg = is_allowed(question)
    if not allowed:
        print(msg)
        print()  
        continue

    # Generate response using rag_chain (streaming)
    print("Assistant: ", end="", flush=True)
    for chunk in rag_chain.stream(question):
        print(chunk, end="", flush=True)
    print("\n")