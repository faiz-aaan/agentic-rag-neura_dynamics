# AI Engineer Assignment: Agentic RAG Pipeline 🤖

This project is an AI Engineer assignment submission for Neura Dynamics that demonstrates a robust, agentic pipeline using **LangChain**, **LangGraph**, and **LangSmith**. It features a "Senior Agent" capable of intelligent decision-making, real-time data fetching, and document retrieval (RAG), accessible via a clean **Streamlit** interface.

## 📌 Objective
To develop a simple AI pipeline that demonstrates an understanding of embeddings, vector databases, RAG, and clean coding practices.

## 🎥 Video Walkthrough
LINK: https://www.loom.com/share/935e848273d642529017c14a58a259fd
*Explanation of the code structure, LangSmith evaluation results, and a live demo of the application.* 

![Agent Workflow Diagram](workflow_graph.png)

## 🚀 Key Features
The application fulfills all assignment requirements:

1.  **Agentic Workflow (LangGraph):** A stateful graph that decides whether to answer directly, fetch weather data, or retrieve document context
2.  **Real-time Tooling:** Integration with **OpenWeatherMap API** to fetch live weather updates
3.  **RAG Pipeline:** Document ingestion (PDF), chunking, and embedding generation stored in **Qdrant Cloud**.
4.  **Vector Retrieval:** Semantic search implementation to query and summarize stored information.
5.  **Observability:** Full integration with **LangSmith** to evaluate and trace LLM responses.
6. **User Interface:** A functional, user-friendly Chat UI built with **Streamlit**.
7. **Robust Testing:** Comprehensive `pytest` suite covering API handling, LLM logic, and retrieval.

## 🛠️ Tech Stack
* **Orchestration:** LangChain, LangGraph
* **Vector Database:** Qdrant (Cloud)
* **LLM:** GPT-4o (via OpenAI)
* **Observability:** LangSmith
* **Frontend:** Streamlit
* **Testing:** Pytest

## 📂 Project Architecture
The core logic acts as a "Router":
1.  **User Input:** Captures query via Streamlit.
2.  **Decision Node:** The Agent (LLM) analyzes intent.
    * *Intent: Weather* → Calls `get_weather` tool.
    * *Intent: Job/Doc Query* → Calls `rag_pipeline` tool.
    * *Intent: General Chat* → Responds directly.
3.  **Processing:** Tools fetch data (API or Qdrant) and pass it back to the LLM for synthesis.
4.  **Output:** Final response streamed to the UI.

## ⚙️ Setup & Installation

#### 1. Clone the Repository
bash
git clone https://github.com/faiz-aaan/agentic-rag-neura_dynamics
cd agentic-rag-neura_dynamics

#### 2. Create & Activate Virtual Environment
Windows:

bash
python -m venv .venv
.venv\Scripts\activate

# Create a '.env':
Create .env file and paste the credentials as shown in .env.example file

bash
pip install -r requirements.txt

🏃‍♂️ How to Run
# Step 1: Start the App
Run the Streamlit server:

bash
streamlit run app.py

# Step 2: Configure Credentials
The app will open in your browser.
Open the Sidebar (left panel).
Enter your API Keys for:

OpenAI
LangChain (LangSmith)
OpenWeatherMap
Qdrant (Cloud URL & Key)
Click "Save & Connect".

# Step 3: Upload Your Knowledge Base
In the Sidebar, look for the "Upload Knowledge Base (PDF)" section.

Upload a PDF file (e.g., a Job Description, Report, or Recipe).

Click "Ingest Document".

Wait for the success message confirming the document has been processed.

Step 4: Chat!
You can now ask the agent questions such as:

"What are the requirements listed in the PDF?"

"Summarize the document."

"What is the weather in London?"

🧪 Testing
To verify that the agent's logic (Routing, API handling, and Data cleaning) is working correctly, run the test suite:

bash
python -m pytest
python -m pytest -v

