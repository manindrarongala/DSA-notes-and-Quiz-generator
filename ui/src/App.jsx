import React, { useState, useRef, useEffect } from 'react';
import { BookOpen, Loader2, Send } from 'lucide-react';
import ReactMarkdown from 'react-markdown';
import './App.css';

function App() {
  const [query, setQuery] = useState('');
  const [isGeneratingNotes, setIsGeneratingNotes] = useState(false);
  const [isGeneratingQuiz, setIsGeneratingQuiz] = useState(false);
  const [notes, setNotes] = useState(null);
  const [quiz, setQuiz] = useState(null);
  const [error, setError] = useState(null);
  
  const quizStartRef = useRef(null);

  const executeSearch = async (searchQuery) => {
    if (searchQuery.trim() === '') return;
    
    setIsGeneratingNotes(true);
    setError(null);
    setNotes(null);
    setQuiz(null);
    setQuery('');
    
    try {
      const response = await fetch('http://localhost:8000/api/generate_notes', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ query: searchQuery.trim() })
      });
      
      const data = await response.json();
      
      if (data.status === 'success') {
        setNotes(data.markdown_content);
      } else {
        setError(data.message || 'Failed to generate notes.');
      }
    } catch (err) {
      setError('Connection to backend failed. Is the FastAPI server running on port 8000?');
    } finally {
      setIsGeneratingNotes(false);
    }
  };

  const handleSearch = (e) => {
    if (e.key === 'Enter') {
      executeSearch(query);
    }
  };

  const handleSearchClick = () => {
    executeSearch(query);
  };

  const handleGenerateQuiz = async () => {
    setIsGeneratingQuiz(true);
    setError(null);
    try {
      const response = await fetch('http://localhost:8000/api/generate_quiz', {
        method: 'POST',
      });
      const data = await response.json();
      if (data.status === 'success') {
        setQuiz(data.quiz_markdown);
      } else {
        setError(data.message || 'Failed to generate quiz.');
      }
    } catch (err) {
      setError('Connection failed when generating quiz.');
    } finally {
      setIsGeneratingQuiz(false);
    }
  };

  // Scroll to quiz when it finishes generating
  useEffect(() => {
    if (quiz && quizStartRef.current) {
      quizStartRef.current.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  }, [quiz]);

  return (
    <div className="app-container">
      {/* Top Header */}
      <header className="header">
        <h1>DSA Master Notes & Quiz Generator</h1>
        <p>Generate comprehensive textbook-style notes and MCQs on any Data Structure or Algorithm.</p>
      </header>

      {/* Dynamic Main Stage */}
      <div className="main-content">
        {!notes && !isGeneratingNotes && !error && (
          <div className="hero-state">
            <div className="bot-icon-wrapper">
              <BookOpen size={80} strokeWidth={1.5} opacity={0.6} />
            </div>
            <div className="hero-text">What topic would you like to master today?</div>
          </div>
        )}

        {isGeneratingNotes && (
          <div className="loading-state">
            <Loader2 className="spinner" size={48} />
            <div className="loading-text">Analyzing context and generating strictly-grounded notes...</div>
          </div>
        )}

        {error && !isGeneratingQuiz && (
          <div className="error-state">
            ⚠️ {error}
          </div>
        )}

        {notes && (
           <div className="results-container">
             <div className="markdown-wrapper">
               <ReactMarkdown>{notes}</ReactMarkdown>
             </div>
             
             {!quiz && !isGeneratingQuiz && (
               <div className="quiz-prompt">
                 <h3>Test Your Knowledge!</h3>
                 <p>Would you like a complex multiple-choice quiz based purely on these strictly-grounded notes?</p>
                 <button onClick={handleGenerateQuiz} className="quiz-btn">Yes, Generate Quiz</button>
               </div>
             )}

             {isGeneratingQuiz && (
               <div className="quiz-prompt">
                 <Loader2 className="spinner" size={32} />
                 <p>Building localized MCQs purely from generated context...</p>
               </div>
             )}
             
             {error && isGeneratingQuiz && (
               <div className="error-state">
                 ⚠️ {error}
               </div>
             )}
             
             {quiz && (
               <div className="quiz-container" ref={quizStartRef}>
                 <div className="quiz-header">📝 RAG Generated Quiz</div>
                 <div className="markdown-wrapper quiz-body">
                   <ReactMarkdown>{quiz}</ReactMarkdown>
                 </div>
               </div>
             )}
           </div>
        )}
      </div>

      {/* Bottom Fixed Chat Area */}
      <div className="chat-container">
        <div className="input-wrapper">
          <input 
            type="text" 
            className="premium-input round-pill" 
            placeholder="Enter a DSA topic..." 
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={handleSearch}
            disabled={isGeneratingNotes}
          />
          <button 
            className="send-button pill-button"
            onClick={handleSearchClick}
            disabled={isGeneratingNotes || query.trim() === ''}
            title="Send Query"
          >
            <Send size={18} />
          </button>
        </div>
      </div>
    </div>
  );
}

export default App;
