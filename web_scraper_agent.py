from ddgs import DDGS
from langchain_core.documents import Document

def perform_web_search(missing_topics: list[str]) -> list[Document]:
    """
    Searches DuckDuckGo for missing topics and returns them as Document chunks.
    """
    if not missing_topics:
        return []

    print(f"\n🌐 [Web Agent] Searching the live web to fill knowledge gaps: {missing_topics}")
    
    scraped_docs = []
    
    with DDGS() as ddgs:
        for topic in missing_topics:
            print(f"   -> Searching: '{topic}'...")
            try:
                # Get top 2 results for each missing topic
                results = list(ddgs.text(topic, max_results=2))
                
                for res in results:
                    title = res.get('title', 'Unknown Title')
                    body = res.get('body', '')
                    url = res.get('href', 'Unknown URL')
                    
                    if body:
                        # Create a chunk with the web content
                        content = f"[WEB SOURCE: {url}]\nTitle: {title}\nContent: {body}"
                        scraped_docs.append(Document(page_content=content, metadata={"source": url}))
            except Exception as e:
                print(f"   -> Search failed for '{topic}': {e}")
                
    print(f"✅ [Web Agent] Successfully scraped {len(scraped_docs)} web snippets to supplement the DB.")
    return scraped_docs

if __name__ == "__main__":
    # Test the web scraper
    test_topics = ["Python implementation of Dijkstra's algorithm"]
    docs = perform_web_search(test_topics)
    for doc in docs:
        print("\n---")
        print(doc.page_content)
