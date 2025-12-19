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
    # Mock PyPDFLoader
    mock_loader_instance = mock_loader.return_value
    mock_loader_instance.load.return_value = [
        Document(page_content="Full content of page 1."),
        Document(page_content="Full content of page 2.")
    ]

    # Mock RecursiveCharacterTextSplitter
    mock_splitter_instance = mock_splitter.return_value
    mock_splitter_instance.split_documents.return_value = [
        Document(page_content="Chunk 1."),
        Document(page_content="Chunk 2."),
        Document(page_content="Chunk 3.")
    ]
    
    # Mock OpenAIEmbeddings
    mock_embeddings_instance = mock_embeddings.return_value

    # 2. Call the function
    pdf_path = "dummy_document.pdf"
    ingest_documents(pdf_path)

    # 3. Assertions
    # Assert PyPDFLoader was called with the correct path
    mock_loader.assert_called_once_with(pdf_path)
    
    # Assert RecursiveCharacterTextSplitter was initialized correctly
    mock_splitter.assert_called_once_with(chunk_size=1000, chunk_overlap=200)
    mock_splitter_instance.split_documents.assert_called_once_with(mock_loader_instance.load.return_value)

    # Assert OpenAIEmbeddings was initialized
    mock_embeddings.assert_called_once_with(model="text-embedding-3-small")

    # Assert QdrantVectorStore.from_documents was called with the correct, chunked documents
    mock_qdrant.from_documents.assert_called_once_with(
        mock_splitter_instance.split_documents.return_value,
        embedding=mock_embeddings_instance,
        url=None,  # os.getenv("QDRANT_URL") will be None in test env without mocking os.environ
        api_key=None, # os.getenv("QDRANT_KEY") will be None
        collection_name="neura_collection"
    )
