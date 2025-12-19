import os
import requests
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_qdrant import QdrantVectorStore
from langchain_openai import OpenAIEmbeddings

load_dotenv()

@tool
def get_weather(city: str):
    """Get the current weather for a given city."""
    # Read env vars inside the function to support dynamic updates from Streamlit
    api_key = os.getenv("OPEN_WEATHER_API_KEY")
    base_url = "http://api.openweathermap.org/data/2.5/weather"
    params = {
        "q": city,
        "appid": api_key,
        "units": "metric"
    }
    try:
        response = requests.get(base_url, params=params)
        data = response.json()
        if data["cod"] != 200:
            return f"Error: {data['message']}"
        weather_desc = data["weather"][0]["description"]
        temp = data["main"]["temp"]
        return f"Location: {city}, Weather: {weather_desc}, Temp: {temp}°C"
    except Exception as e:
        return f"Error fetching weather data: {str(e)}"

@tool
def rag_pipeline(query: str):
    """
    Retrieve information from the uploaded document. 
    Useful for specific questions, requirements, or details from the file.
    """
    # Read env vars inside the function
    qdrant_url = os.getenv("QDRANT_URL")
    qdrant_key = os.getenv("QDRANT_KEY")
    collection_name = os.getenv("QDRANT_COLLECTION_NAME", "neura_collection_3") # Default if not set

    try:
        vectorstore = QdrantVectorStore.from_existing_collection(
            embedding=OpenAIEmbeddings(),
            collection_name=collection_name,
            url=qdrant_url,
            api_key=qdrant_key,
        )
        
        retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
        results = retriever.invoke(query)
        
        cleaned_content = [doc.page_content.replace("\n", " ").strip() for doc in results]
        return "\n\n".join(cleaned_content)

    except Exception as e:
        return f"Error retrieving from Qdrant: {str(e)}"

ALL_TOOLS = [get_weather, rag_pipeline]