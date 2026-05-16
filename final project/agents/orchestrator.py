import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

embeddings = None
vectorstore = None

def get_rag_context(query: str):
    global embeddings, vectorstore
    try:
        if embeddings is None:
            embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        if vectorstore is None:
            vectorstore = FAISS.load_local("rag/faiss_index", embeddings, allow_dangerous_deserialization=True)
            
        docs = vectorstore.similarity_search(query, k=3)
        return "\n".join([doc.page_content for doc in docs])
    except Exception as e:
        print(f"RAG Error: {e}")
        return "No specific guidelines found in knowledge base."

def run_event_planner(event_type: str, city: str, budget: float, preferences: str, budget_breakdown: dict):
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.7)
    
    # Research Agent / RAG step
    rag_context = get_rag_context(f"best timeline and vendors for {event_type}")
    
    # Planner Agent Prompt
    prompt_template = """
    You are an expert AI Event Planner for Festiva Planner AI.
    Your task is to create a complete event plan based on the user's requirements.
    
    User Requirements:
    - Event Type: {event_type}
    - City: {city}
    - Total Budget: ₹{budget}
    - Preferences: {preferences}
    
    Machine Learning Predicted Budget Breakdown:
    {budget_breakdown}
    
    Event Knowledge Base Guidelines (RAG Context):
    {rag_context}
    
    Please provide a detailed and engaging response that includes:
    1. A beautiful introductory paragraph.
    2. A step-by-step Timeline based on the knowledge base guidelines.
    3. A Task Checklist.
    4. Vendor Category Suggestions (tailored for {city} and the specific budget).
    
    Format your response in Markdown.
    """
    
    prompt = PromptTemplate(
        input_variables=["event_type", "city", "budget", "preferences", "budget_breakdown", "rag_context"],
        template=prompt_template
    )
    
    chain = prompt | llm
    
    result = chain.invoke({
        "event_type": event_type,
        "city": city,
        "budget": budget,
        "preferences": preferences,
        "budget_breakdown": str(budget_breakdown),
        "rag_context": rag_context
    })
    
    # Depending on the version of LangChain, it might return an AIMessage or a string.
    if hasattr(result, 'content'):
        return result.content
    return str(result)
