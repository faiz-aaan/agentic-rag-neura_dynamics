import pytest
from unittest.mock import MagicMock, patch
from langchain_core.documents import Document
from ingest import ingest_documents

@patch('ingest.os.getenv', return_value=None)
@patch('ingest.PyPDFLoader')
@patch('ingest.RecursiveCharacterTextSplitter')
@patch('ingest.QdrantVectorStore')
@patch('ingest.OpenAIEmbeddings')
def test_ingest_documents_pipeline(mock_embeddings, mock_qdrant, mock_splitter, mock_loader, mock_getenv):
    """
    Tests the full ingest_documents pipeline to ensure components are called correctly.
    """
    # 1. Setup Mocks
    mock_loader_instance = mock_loader.return_value
    mock_loader_instance.load.return_value = [
        Document(page_content="Full content of page 1."),
        Document(page_content="Full content of page 2.")
    ]

    mock_splitter_instance = mock_splitter.return_value
    mock_splitter_instance.split_documents.return_value = [
        Document(page_content="Chunk 1."),
        Document(page_content="Chunk 2."),
        Document(page_content="Chunk 3.")
    ]
    
    mock_embeddings_instance = mock_embeddings.return_value

    # 2. Call the function (FIXED: Added collection_name argument)
    pdf_path = "dummy_document.pdf"
    collection_name = "test_collection_123"
    
    ingest_documents(pdf_path, collection_name)

    # 3. Assertions
    mock_loader.assert_called_once_with(pdf_path)
    
    mock_splitter.assert_called_once_with(chunk_size=1000, chunk_overlap=200)
    mock_splitter_instance.split_documents.assert_called_once_with(mock_loader_instance.load.return_value)

    mock_embeddings.assert_called_once_with(model="text-embedding-3-small")

    # Assert Qdrant was called with the specific collection name we passed
    mock_qdrant.from_documents.assert_called_once_with(
        mock_splitter_instance.split_documents.return_value,
        embedding=mock_embeddings_instance,
        url=None, 
        api_key=None,
        collection_name=collection_name  # This must match what we passed above
    )