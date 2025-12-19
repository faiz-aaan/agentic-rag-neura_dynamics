import pytest
from unittest.mock import MagicMock, patch
from langchain_core.documents import Document
from tools import get_weather, rag_pipeline

@patch('tools.requests.get')
def test_get_weather_success(mock_get):
    """
    Test the get_weather tool for a successful API call.
    """
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "weather": [{"description": "clear sky"}],
        "main": {"temp": 15.0},
        "cod": 200
    }
    mock_get.return_value = mock_response

    # Call the tool using .invoke
    result = get_weather.invoke({"city": "London"})

    expected_result = "Location: London, Weather: clear sky, Temp: 15.0°C"
    assert result == expected_result

@patch('tools.requests.get')
def test_get_weather_api_error(mock_get):
    """
    Test the get_weather tool for an API error.
    """
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "cod": "404",
        "message": "city not found"
    }
    mock_get.return_value = mock_response

    result = get_weather.invoke({"city": "InvalidCity"})
    assert "Error: city not found" in result

# Patch os.getenv so we can control the collection name
@patch('tools.os.getenv')
@patch('tools.OpenAIEmbeddings')
@patch('tools.QdrantVectorStore')
def test_rag_pipeline_success(mock_qdrant, mock_embeddings, mock_getenv):
    """
    Test the rag_pipeline tool.
    """
    # 1. Setup Mock for os.getenv
    # We define what os.getenv returns when called
    def getenv_side_effect(key, default=None):
        if key == "QDRANT_COLLECTION_NAME":
            return "test_collection_env"
        if key == "QDRANT_URL":
            return "http://mock-url"
        return default
    
    mock_getenv.side_effect = getenv_side_effect

    # 2. Setup Mock Retriever and Qdrant
    mock_retriever = MagicMock()
    mock_retriever.invoke.return_value = [
        Document(page_content="Chunk 1."),
        Document(page_content="Chunk 2.")
    ]
    
    mock_vectorstore = MagicMock()
    mock_vectorstore.as_retriever.return_value = mock_retriever
    mock_qdrant.from_existing_collection.return_value = mock_vectorstore

    # 3. Call the Tool (using .invoke because it is a @tool)
    result = rag_pipeline.invoke({"query": "test query"})

    # 4. Assertions
    expected_result = "Chunk 1.\n\nChunk 2."
    assert result == expected_result
    
    # Verify Qdrant was initialized with the collection name we mocked above
    mock_qdrant.from_existing_collection.assert_called_with(
        embedding=mock_embeddings.return_value,
        collection_name="test_collection_env",
        url="http://mock-url",
        api_key=None
    )