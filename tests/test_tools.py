import pytest
from unittest.mock import MagicMock
from langchain_core.documents import Document
from tools import get_weather, rag_pipeline

def test_get_weather_success(mocker):
    """
    Test the get_weather function for a successful API call.
    """
    # Mock the requests.get call
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "weather": [{"description": "clear sky"}],
        "main": {"temp": 15.0},
        "cod": 200
    }
    mock_get = mocker.patch('tools.requests.get', return_value=mock_response)

    # Call the function
    city = "London"
    result = get_weather.invoke({"city": city})

    # Assert the result
    expected_result = "Location: London, Weather: clear sky, Temp: 15.0°C"
    assert result == expected_result
    mock_get.assert_called_once()

def test_get_weather_api_error(mocker):
    """
    Test the get_weather function for an API error (e.g., city not found).
    """
    # Mock the requests.get call to return an error
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "cod": "404",
        "message": "city not found"
    }
    mock_get = mocker.patch('tools.requests.get', return_value=mock_response)

    # Call the function
    city = "InvalidCity"
    result = get_weather.invoke({"city": city})

    # Assert the result
    expected_error = "Error: city not found"
    assert result == expected_error
    mock_get.assert_called_once()

def test_rag_pipeline_success(mocker):
    """
    Test the rag_pipeline function to ensure it retrieves and formats documents correctly.
    """
    # Mock the chain of calls for Qdrant and embeddings
    mock_retriever = MagicMock()
    mock_retriever.invoke.return_value = [
        Document(page_content="This is the first document chunk.\n"),
        Document(page_content="This is the second document chunk.")
    ]

    mock_vectorstore = MagicMock()
    mock_vectorstore.as_retriever.return_value = mock_retriever

    mocker.patch('tools.OpenAIEmbeddings', autospec=True)
    mock_qdrant_from_collection = mocker.patch('tools.QdrantVectorStore.from_existing_collection', return_value=mock_vectorstore)

    # Call the function
    query = "What is the process?"
    result = rag_pipeline.invoke({"query": query})

    # Assert the result
    expected_result = "This is the first document chunk.\n\nThis is the second document chunk."
    assert result == expected_result
    mock_qdrant_from_collection.assert_called_once()
    mock_vectorstore.as_retriever.assert_called_once_with(search_kwargs={"k": 3})
    mock_retriever.invoke.assert_called_once_with(query)
