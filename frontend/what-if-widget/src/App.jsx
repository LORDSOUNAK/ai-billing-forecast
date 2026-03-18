import { useState, useRef, useEffect } from 'react';

// Mock data response
const MOCK_API_RESPONSE = {
  narrative: "Projected Q2 EMEA revenue impact: -$2.3M (from $45.1M to $42.8M). Based on the simulated 5% increase in cancellation rate, we observe a downstream adjustment in the revenue forecast. Top 3 at-risk segments are SME, Enterprise Software, and Financial Services.",
  data: [
    { "REGION": "EMEA", "PROJECTED_REVENUE": 42800000 },
    { "REGION": "AMER", "PROJECTED_REVENUE": 55100000 },
    { "REGION": "APAC", "PROJECTED_REVENUE": 21300000 }
  ]
};

const formatCurrency = (val) => new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD', maximumSignificantDigits: 3 }).format(val);

export default function App() {
  const [messages, setMessages] = useState([
    { role: 'assistant', text: "Hello! I'm the Billing Forecast Analyzer. You can ask me to simulate what-if scenarios, e.g. 'What if EMEA cancellation rate increases by 5%?'" }
  ]);
  const [inputVal, setInputVal] = useState('');
  const [loading, setLoading] = useState(false);
  const messagesEndRef = useRef(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages, loading]);

  const handleSend = async () => {
    if (!inputVal.trim()) return;
    const userMsg = inputVal.trim();
    setMessages(prev => [...prev, { role: 'user', text: userMsg }]);
    setInputVal('');
    setLoading(true);

    // Simulate API call to Lambda/API Gateway
    try {
      // In production:
      // const res = await fetch('YOUR_API_GATEWAY_URL', {
      //   method: 'POST', body: JSON.stringify({ query: userMsg })
      // });
      // const data = await res.json();
      
      // Using mock for demonstration
      await new Promise(r => setTimeout(r, 1500));
      const data = MOCK_API_RESPONSE;
      
      setMessages(prev => [...prev, { role: 'assistant', text: data.narrative, data: data.data }]);
    } catch (err) {
      setMessages(prev => [...prev, { role: 'assistant', text: "Error: Could not reach the forecasting engine." }]);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="chat-widget">
      <div className="chat-header">
        <div className="header-icon">
          <svg fill="currentColor" viewBox="0 0 20 20"><path d="M10 2a8 8 0 100 16 8 8 0 000-16zm-3.5 9a1.5 1.5 0 110-3 1.5 1.5 0 010 3zm7 0a1.5 1.5 0 110-3 1.5 1.5 0 010 3zm-3.5 4c-2.33 0-4.32-1.45-5.12-3.5h10.24c-.8 2.05-2.79 3.5-5.12 3.5z"/></svg>
        </div>
        <div>
          <h2>AI Forecaster</h2>
          <span className="status"><span className="dot"></span> Online</span>
        </div>
      </div>
      
      <div className="chat-body">
        {messages.map((msg, idx) => (
          <div key={idx} className={`message-row ${msg.role}`}>
            <div className={`message-bubble ${msg.role}`}>
              <p>{msg.text}</p>
              {msg.data && (
                <div className="data-table">
                  <table>
                    <thead>
                      <tr>
                        <th>Region</th>
                        <th className="right-align">Projected Revenue</th>
                      </tr>
                    </thead>
                    <tbody>
                      {msg.data.map((row, i) => (
                        <tr key={i}>
                          <td>{row.REGION}</td>
                          <td className="right-align">{formatCurrency(row.PROJECTED_REVENUE)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          </div>
        ))}
        {loading && (
          <div className="message-row assistant">
            <div className="message-bubble assistant typing-indicator">
              <span></span><span></span><span></span>
            </div>
          </div>
        )}
        <div ref={messagesEndRef} />
      </div>

      <div className="chat-footer">
        <input 
          type="text" 
          value={inputVal} 
          onChange={(e) => setInputVal(e.target.value)} 
          placeholder="Ask a what-if question..." 
          onKeyDown={(e) => { if (e.key === 'Enter') handleSend(); }}
        />
        <button onClick={handleSend} disabled={!inputVal.trim() || loading}>
          <svg fill="currentColor" viewBox="0 0 20 20"><path d="M10.894 2.553a1 1 0 00-1.788 0l-7 14a1 1 0 001.169 1.409l5-1.429A1 1 0 009 15.571V11a1 1 0 112 0v4.571a1 1 0 00.725.962l5 1.428a1 1 0 001.17-1.408l-7-14z"/></svg>
        </button>
      </div>
    </div>
  );
}
