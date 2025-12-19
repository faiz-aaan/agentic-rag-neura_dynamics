import streamlit as st
import os
import uuid
import tempfile
from dotenv import load_dotenv

# Load existing .env if present (for local dev convenience)
load_dotenv()

# Page Config
st.set_page_config(page_title="AI Agentic RAG", layout="centered")
st.title("🤖 Senior AI Agent")

# --- Session State Setup ---
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []
if "collection_name" not in st.session_state:
    st.session_state.collection_name = "neura_collection_3" # Default

# --- Sidebar: Configuration ---
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # Inputs (Pre-filled from .env if available)
    openai_key = st.text_input("OpenAI API Key", type="password", value=os.getenv("OPENAI_API_KEY", ""))
    langchain_key = st.text_input("LangSmith API Key", type="password", value=os.getenv("LANGCHAIN_API_KEY", ""))
    weather_key = st.text_input("Weather API Key", type="password", value=os.getenv("OPEN_WEATHER_API_KEY", ""))
    qdrant_url = st.text_input("Qdrant URL", value=os.getenv("QDRANT_URL", ""))
    qdrant_key = st.text_input("Qdrant Key", type="password", value=os.getenv("QDRANT_KEY", ""))
    
    if st.button("Save & Connect"):
        os.environ["OPENAI_API_KEY"] = openai_key
        os.environ["LANGCHAIN_API_KEY"] = langchain_key
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_PROJECT"] = "Neura Dynamics Assignment - 3" # Auto-create project
        os.environ["OPEN_WEATHER_API_KEY"] = weather_key
        os.environ["QDRANT_URL"] = qdrant_url
        os.environ["QDRANT_KEY"] = qdrant_key
        os.environ["QDRANT_COLLECTION_NAME"] = st.session_state.collection_name
        
        # Clear cache to force rebuild of agent with new keys
        st.cache_resource.clear()
        st.success("Connected!")
        st.rerun()

    st.divider()
    
    # File Uploader
    uploaded_file = st.file_uploader("📄 Upload Knowledge Base (PDF)", type="pdf")
    
    if uploaded_file and st.button("Ingest Document"):
        with st.spinner("Ingesting..."):
            try:
                # Import here to avoid loading before env vars are set
                from ingest import ingest_documents
                
                # Save temp file
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.getvalue())
                    tmp_path = tmp.name
                
                # Create unique collection for this upload
                new_collection = "neura_collection_3"
                
                # Ingest
                ingest_documents(tmp_path, new_collection)
                
                # Update Session
                st.session_state.collection_name = new_collection
                os.environ["QDRANT_COLLECTION_NAME"] = new_collection
                os.remove(tmp_path)
                
                st.cache_resource.clear() # Reset agent to use new collection
                st.success(f"Ingested! Switched to collection: {new_collection}")
            except Exception as e:
                st.error(f"Ingestion failed: {e}")

# --- Main Chat ---
# Import graph creator only after configuration
if os.environ.get("OPENAI_API_KEY"):
    from graph import create_agent_workflow
    
    # Initialize Agent
    try:
        app = create_agent_workflow(collection_name=st.session_state.collection_name)
        
        # Display History
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        # Chat Input
        if prompt := st.chat_input("Ask about the weather or your document..."):
            # Add User Message
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            # Generate Response
            with st.chat_message("assistant"):
                message_placeholder = st.empty()
                full_response = ""
                
                # Config for Memory
                config = {"configurable": {"thread_id": st.session_state.thread_id}}
                
                # Stream the graph
                inputs = {"messages": [("user", prompt)]}
                
                for event in app.stream(inputs, config=config):
                    for node_name, values in event.items():
                        if "messages" in values:
                            last_msg = values["messages"][-1]
                            
                            tool_calls = getattr(last_msg, "tool_calls", None)
                            
                            if last_msg.content and not tool_calls:
                                full_response = last_msg.content
                                message_placeholder.markdown(full_response)
                
                # Save Assistant Message
                if full_response:
                    st.session_state.messages.append({"role": "assistant", "content": full_response})

    except Exception as e:
        st.error(f"Error initializing agent: {e}")

else:
    st.info("👈 Please configure your API Keys in the sidebar to start.")