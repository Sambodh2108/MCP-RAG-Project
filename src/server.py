
from mcp.server.fastmcp import FastMCP
from .retrieval import search_documents
# Create MCP server
mcp = FastMCP("RAG Knowledge Assistant")


# Expose document search as an MCP tool
@mcp.tool()
def search_rag_documents(query: str, top_k: int = 3) -> str:
    """
    Search the PDF knowledge base and return relevant information.

    Args:
        query: The question to search for.
        top_k: Number of relevant chunks to retrieve.
    """

    if not query.strip():
        return "Please provide a valid search query."

    if not 1 <= top_k <= 10:
        return "top_k must be between 1 and 10."

    results = search_documents(query, top_k)

    if not results:
        return "No relevant documents found."

    response = []

    for i, result in enumerate(results, start=1):
        response.append(
            f"""
Result {i}
Source: {result['source']}
Page: {result['page']}
Similarity: {result['similarity_score']}

Content:
{result['text']}
"""
        )

    return "\n".join(response)


# Start MCP server using standard input/output
if __name__ == "__main__":
    mcp.run()
