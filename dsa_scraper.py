import os
import time
import json
import random
import hashlib
import re
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse

try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sync_playwright = None

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/114.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
}

def clean_data(text):
    if not text:
        return ""
    # Remove excessive whitespace
    text = " ".join(text.split())
    # Exclusion phrases to strip navigation text
    exclusion_phrases = ["View Answer", "Show Answer", "Hide Answer", "Workspace", "Discuss", "Report", "Share", "Click Here"]
    for phrase in exclusion_phrases:
        text = text.replace(phrase, "")
    return text.strip()

def validate_data(q_dict):
    q = q_dict.get('question', '').strip()
    opts = q_dict.get('options', [])
    ans = q_dict.get('answer', '').strip()
    
    if not q: return False
    if len(opts) < 2: return False
    # If the answer isn't present, we reject it
    if not ans: return False
    return True

def get_question_hash(question_text):
    return hashlib.md5(question_text.lower().encode('utf-8')).hexdigest()

def fetch_page(url, retries=3):
    time.sleep(random.uniform(1, 3))
    for i in range(retries):
        try:
            resp = requests.get(url, headers=HEADERS, timeout=10)
            if resp.status_code == 200:
                return resp.text
            elif resp.status_code == 404:
                print(f"Page not found (404): {url}")
                return None
            else:
                print(f"Status {resp.status_code} for {url}. Retrying...")
                time.sleep(2)
        except Exception as e:
            print(f"Error fetching {url}: {e}. Retrying ({i+1}/{retries})...")
            time.sleep(2)
    return None

def fetch_page_dynamic(url):
    if sync_playwright is None:
        print("Playwright is not installed. Skipping dynamic fetch.")
        return None
    print(f"Falling back to Playwright for {url}")
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page()
            page.set_extra_http_headers(HEADERS)
            page.goto(url, timeout=60000, wait_until="networkidle")
            content = page.content()
            browser.close()
            return content
    except Exception as e:
        print(f"Playwright error on {url}: {e}")
        return None

# --- PARSERS ---

def parse_indiabix(html, url):
    questions_data = []
    if not html: return questions_data, None
    soup = BeautifulSoup(html, 'html.parser')
    
    containers = soup.find_all('div', class_='bix-div-container')
    for c in containers:
        q_td = c.find('div', class_='bix-td-qtxt')
        if not q_td: continue
        question = clean_data(q_td.get_text())
        
        opts_td = c.find_all('div', class_='bix-td-option-val')
        options = [clean_data(opt.get_text()) for opt in opts_td]
        
        ans_input = c.find('input', class_='jq-hdnakq')
        answer_key = ans_input['value'] if ans_input else ""
        
        answer = answer_key # fallback
        if options and answer_key:
            # Indiabix generally uses A, B, C, D
            idx = ord(answer_key) - ord('A')
            if 0 <= idx < len(options):
                answer = options[idx]
                
        expl_div = c.find('div', class_='bix-ans-description')
        explanation = clean_data(expl_div.get_text()) if expl_div else ""
        
        q_dict = {
            "question": question,
            "options": options,
            "answer": answer,
            "explanation": explanation,
            "metadata": {
                "source": "indiabix",
                "topic": "data structures",
                "url": url
            }
        }
        questions_data.append(q_dict)
            
    # Pagination
    next_page = None
    next_link = soup.find('a', string=re.compile(r'Next', re.IGNORECASE))
    if next_link and next_link.has_attr('href'):
        next_page = urljoin(url, next_link['href'])
        
    return questions_data, next_page

def parse_sanfoundry(html, url):
    questions_data = []
    if not html: return questions_data, None
    soup = BeautifulSoup(html, 'html.parser')
    
    # Text-based heuristic parsing for Sanfoundry
    content_div = soup.find('div', class_='entry-content')
    if content_div:
        paragraphs = content_div.find_all(['p', 'div'])
        current_q = None
        current_opts = []
        current_ans = ""
        current_exp = ""
        
        for p in paragraphs:
            text = clean_data(p.get_text())
            if not text:
                continue
                
            # Regex to detect start of a question (e.g., "1. What is...")
            if re.match(r'^\d+\.\s+', text):
                # Save previous
                if current_q:
                    questions_data.append({
                        "question": current_q,
                        "options": current_opts,
                        "answer": current_ans,
                        "explanation": current_exp,
                        "metadata": {"source": "sanfoundry", "topic": "data structures", "url": url}
                    })
                current_q = re.sub(r'^\d+\.\s+', '', text)
                current_opts = []
                current_ans = ""
                current_exp = ""
            elif re.match(r'^[a-d]\)', text):
                current_opts.append(re.sub(r'^[a-d]\)\s*', '', text))
            elif text.startswith("Answer:"):
                ans_char = text.replace("Answer:", "").strip().lower()
                if current_opts and ans_char in ['a', 'b', 'c', 'd']:
                    idx = ord(ans_char) - ord('a')
                    if 0 <= idx < len(current_opts):
                        current_ans = current_opts[idx]
                else:
                    current_ans = ans_char
            elif text.startswith("Explanation:"):
                current_exp = text.replace("Explanation:", "").strip()

        if current_q:
             questions_data.append({
                "question": current_q,
                "options": current_opts,
                "answer": current_ans,
                "explanation": current_exp,
                "metadata": {"source": "sanfoundry", "topic": "data structures", "url": url}
            })
             
    # Find next page based on numeric pagination or 'Next' link
    next_page = None
    nav = soup.find('div', class_='nav-links')
    if nav:
        next_a = nav.find('a', class_='next')
        if next_a and next_a.has_attr('href'):
            next_page = next_a['href']
            
    return questions_data, next_page

def parse_gfg(html, url):
    questions_data = []
    if not html: return questions_data, None
    soup = BeautifulSoup(html, 'html.parser')
    
    # Generic wrapper extraction if GFG uses quiz plugin structure
    questions = soup.find_all('div', class_='gfg-quiz-question-container')
    if not questions:
        questions = soup.find_all('div', class_='wckan-question-container')
        
    for q_div in questions:
        q_text_div = q_div.find('div', class_='question-text')
        if not q_text_div: continue
        question = clean_data(q_text_div.get_text())
        
        options = []
        opt_divs = q_div.find_all('div', class_='option')
        ans = ""
        for opt in opt_divs:
            text = clean_data(opt.get_text())
            options.append(text)
            # Answer is sometimes present via a class e.g., 'correct'
            if 'correct' in opt.get('class', []):
                ans = text
                
        # Look for explanation
        expl_div = q_div.find('div', class_='explanation')
        explanation = clean_data(expl_div.get_text()) if expl_div else ""
        
        q_dict = {
            "question": question,
            "options": options,
            "answer": ans,
            "explanation": explanation,
            "metadata": {
                "source": "geeksforgeeks",
                "topic": "data structures",
                "url": url
            }
        }
        questions_data.append(q_dict)
        
    # Standard wordpress next pagination or other next links
    next_page = None
    next_link = soup.find('a', string=re.compile(r'Next', re.IGNORECASE))
    if next_link and next_link.has_attr('href'):
        next_page = urljoin(url, next_link['href'])
        
    return questions_data, next_page

def parse_prepinsta(html, url):
    questions_data = []
    if not html: return questions_data, None
    soup = BeautifulSoup(html, 'html.parser')
    
    # Find question boxes
    q_boxes = soup.find_all('div', class_='quiz-container')
    if not q_boxes:
        q_boxes = soup.find_all('div', class_='question-box')
        
    for box in q_boxes:
        q_elem = box.find(['h3', 'p', 'div'], class_=re.compile(r'question'))
        if not q_elem: continue
        question = clean_data(q_elem.get_text())
        
        opts = []
        ans = ""
        opt_elems = box.find_all('div', class_=re.compile(r'option'))
        for o in opt_elems:
            opt_text = clean_data(o.get_text())
            opts.append(opt_text)
            if 'correct' in o.get('class', []) or 'true' == o.get('data-correct'):
                ans = opt_text
                
        # Try finding answer block if it was hidden
        if not ans:
            ans_div = box.find('div', class_=re.compile(r'answer'))
            if ans_div:
                ans = clean_data(ans_div.get_text())
                
        expl = ""
        expl_div = box.find('div', class_=re.compile(r'expl'))
        if expl_div:
             expl = clean_data(expl_div.get_text())
             
        q_dict = {
            "question": question,
            "options": opts,
            "answer": ans,
            "explanation": expl,
            "metadata": {
                "source": "prepinsta",
                "topic": "data structures",
                "url": url
            }
        }
        questions_data.append(q_dict)
        
    next_page = None
    next_a = soup.find('a', class_='next')
    if next_a and next_a.has_attr('href'):
        next_page = urljoin(url, next_a['href'])
        
    return questions_data, next_page

def save_incremental(data, filename="dsa_quiz_data.json"):
    # Append to JSON if exists, else create
    existing_data = []
    if os.path.exists(filename):
        try:
            with open(filename, 'r', encoding='utf-8') as f:
                existing_data = json.load(f)
        except json.JSONDecodeError:
            pass
            
    existing_data.extend(data)
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(existing_data, f, indent=4, ensure_ascii=False)

def main():
    start_urls = [
        ("https://www.indiabix.com/data-structures/", "indiabix"),
        ("https://www.sanfoundry.com/1000-data-structure-questions-answers/", "sanfoundry"),
        ("https://www.geeksforgeeks.org/quizzes/data-structures/", "geeksforgeeks"),
        ("https://prepinsta.com/data-structures/", "prepinsta")
    ]
    
    seen_hashes = set()
    filename = "dsa_quiz_data.json"
    
    # Load previously seen hashes if continuing
    if os.path.exists(filename):
         try:
             with open(filename, 'r', encoding='utf-8') as f:
                 old_data = json.load(f)
                 for d in old_data:
                     seen_hashes.add(get_question_hash(d['question']))
         except:
             pass

    for start_url, site in start_urls:
        url = start_url
        page_count = 0
        max_pages = 50 # Safeguard to prevent infinite loops
        
        while url and page_count < max_pages:
            print(f"Scraping [{site}]: {url}")
            html = fetch_page(url)
            questions = []
            next_url = None
            
            # Use appropriate parser
            if site == "indiabix":
                questions, next_url = parse_indiabix(html, url)
            elif site == "sanfoundry":
                questions, next_url = parse_sanfoundry(html, url)
            elif site == "geeksforgeeks":
                questions, next_url = parse_gfg(html, url)
            elif site == "prepinsta":
                questions, next_url = parse_prepinsta(html, url)
                
            # If no questions found via static BeautifulSoup, try Playwright fallback
            if not questions and sync_playwright is not None:
                html = fetch_page_dynamic(url)
                if site == "indiabix":
                    questions, next_url = parse_indiabix(html, url)
                elif site == "sanfoundry":
                    questions, next_url = parse_sanfoundry(html, url)
                elif site == "geeksforgeeks":
                    questions, next_url = parse_gfg(html, url)
                elif site == "prepinsta":
                    questions, next_url = parse_prepinsta(html, url)
            
            # Filter and deduplicate
            valid_new_questions = []
            for q in questions:
                if validate_data(q):
                    q_hash = get_question_hash(q['question'])
                    if q_hash not in seen_hashes:
                        seen_hashes.add(q_hash)
                        valid_new_questions.append(q)
            
            print(f"Found {len(questions)} total, {len(valid_new_questions)} valid & new.")
            
            if valid_new_questions:
                save_incremental(valid_new_questions, filename)
                
            if not questions:
                # If utterly failed to parse any questions even with dynamic, break
                print(f"Failed to extract meaningful data from {url}. Skipping pagination.")
                break
                
            url = next_url
            page_count += 1
            
    print("Scraping completed. Data saved to file.")

if __name__ == "__main__":
    main()
