import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

def create_knowledge_base():
    kb_content = """
# Event Planning Master Guide

## Weddings
A wedding requires 6 to 12 months of planning. The timeline is:
- 12 months out: Determine budget and guest list, hire a planner.
- 9 months out: Book the venue, hire a photographer and caterer.
- 6 months out: Buy attire, send save-the-dates, book florists and decor.
- 3 months out: Finalize menu, send out formal invitations.
- 1 month out: Final dress fittings, timeline creation.

### Popular Wedding Vendor Categories
- **Venue:** Indoor banquet halls, outdoor gardens.
- **Catering:** Buffet style vs plated dinners.
- **Photography:** Pre-wedding shoots, candid photography.
- **Decor:** Floral arrangements, stage setup, lighting.

## Corporate Events
Corporate events usually take 3 to 6 months to plan.
- 6 months out: Define objectives (e.g., networking, product launch), set budget.
- 4 months out: Book venue, plan AV (Audio/Visual) needs.
- 2 months out: Finalize speakers, order promotional materials.
- 1 month out: Send final attendee list, confirm catering.

### Popular Corporate Vendor Categories
- **Venue:** Conference centers, hotel ballrooms.
- **AV Equipment:** Projectors, microphones, PA systems.
- **Catering:** Coffee breaks, boxed lunches.

## Birthday Parties
Birthdays are usually planned 1 to 2 months in advance.
- 2 months out: Pick a theme, finalize guest list.
- 1 month out: Send invites, book entertainer (DJ, magician), order cake.
- 2 weeks out: Buy decorations, finalize food.

### Birthday Vendor Categories
- **Catering:** Finger foods, customized cakes.
- **Entertainment:** DJs, live bands, magicians.
- **Decor:** Balloons, themed props.

## General Budgeting Advice
- Always keep a 5-10% contingency fund for unexpected expenses.
- Venue and catering usually take up the largest chunk of the budget (around 50-60% combined).
- Prioritize spending based on the event's main goal.
"""
    
    os.makedirs('rag', exist_ok=True)
    with open('rag/knowledge.txt', 'w', encoding='utf-8') as f:
        f.write(kb_content)
        
    print("Knowledge base text file created.")

def build_faiss_index():
    print("Loading text into chunks...")
    loader = TextLoader('rag/knowledge.txt', encoding='utf-8')
    docs = loader.load()
    
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    splits = text_splitter.split_documents(docs)
    
    print("Initializing embeddings (HuggingFace)...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    print("Building FAISS index...")
    vectorstore = FAISS.from_documents(splits, embeddings)
    
    vectorstore.save_local("rag/faiss_index")
    print("FAISS index saved successfully at rag/faiss_index.")

if __name__ == "__main__":
    create_knowledge_base()
    build_faiss_index()
