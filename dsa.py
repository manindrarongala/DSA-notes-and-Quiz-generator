import os
from langchain_community.document_loaders import UnstructuredURLLoader

def main():
    urls = [
        "https://www.geeksforgeeks.org/dsa/dsa-tutorial-learn-data-structures-and-algorithms/",
        "https://usaco.guide/dashboard",
        "https://wcipeg.com/wiki/Main_Page",
        "https://cp-algorithms.com/"
    ]

    print("Initializing UnstructuredURLLoader...")
    # Using mode='elements' separates paragraphs, titles, and list items into distinct documents.
    loader = UnstructuredURLLoader(
        urls=urls,
        mode="elements",
        strategy="fast"
    )

    print("Loading documents from URLs...")
    try:
        documents = loader.load()
    except Exception as e:
        print(f"Error loading URLs: {e}")
        return

    print(f"Total elements loaded: {len(documents)}")
    
    cleaned_texts = []
    
    # Ads, navigation, and garbage phrases to filter out
    exclusion_phrases = [
        "skip to content", "skip to navigation", "geeksforgeeks premium", 
        "previous chapter", "next chapter", "all rights reserved", 
        "click here", "read more", "advertisement", "login", "sign up",
        "forgot password", "menu", "search", "table of contents",
        "cookie policy", "terms of service", "privacy policy"
    ]
    
    allowed_categories = ["Title", "NarrativeText", "ListItem", "Table"]

    print("Cleaning extracted data...")
    for doc in documents:
        category = doc.metadata.get("category", "")
        text = doc.page_content.strip()
        
        # Filter out empty or very short strings like nav links
        if len(text) < 5:
            continue
            
        lower_text = text.lower()
        
        # Check if text contains any of the known exclusion phrases
        if any(phrase in lower_text for phrase in exclusion_phrases):
            continue
            
        # Only keep text from allowed structural categories
        if category in allowed_categories:
            cleaned_texts.append(text)

    # Re-combine the clean text
    final_output = "\n\n".join(cleaned_texts)

    output_file = "dsa_extracted_data.txt"
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(final_output)

    print(f"Cleaning complete. Kept {len(cleaned_texts)} elements.")
    print(f"Data saved to {os.path.abspath(output_file)}")

if __name__ == "__main__":
    main()
