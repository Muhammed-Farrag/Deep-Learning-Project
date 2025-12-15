// ============================================================================
// MEDICAL RAG ASSISTANT - DARK THEME
// Professional AI Chat Interface
// ============================================================================

const AppState = {
    sessionId: null,
    queryCount: 0,
    isProcessing: false,
    hasMessages: false,
};

const elements = {
    emptyState: document.getElementById('empty-state'),
    messagesContainer: document.getElementById('messages-container'),
    chatMessages: document.getElementById('chat-messages'),
    userInput: document.getElementById('user-input'),
    sendBtn: document.getElementById('send-btn'),
    newChatBtn: document.getElementById('new-chat-btn'),
    clearChatBtn: document.getElementById('clear-chat-btn'),
    exportBtn: document.getElementById('export-btn'),
    helpBtn: document.getElementById('help-btn'),
    loadingIndicator: document.getElementById('loading-indicator'),
    sessionIdDisplay: document.getElementById('session-id'),
    queryCountDisplay: document.getElementById('query-count'),
    examplePrompts: document.querySelectorAll('.example-prompt'),
    helpModal: document.getElementById('help-modal'),
    closeModalBtn: document.getElementById('close-modal'),
    gotItBtn: document.getElementById('got-it-btn'),
};

const API_CONFIG = {
    // Use current origin so it works whether you open via localhost or 172.x.x.x
    baseURL: window.location.origin,
    endpoints: {
        createSession: '/session/create',
        chat: '/chat',
        reset: '/session/reset',
        history: '/session/history'
    }
};

// ============================================================================
// INITIALIZATION
// ============================================================================
document.addEventListener('DOMContentLoaded', () => {
    console.log('%c🏥 Dr. Stitch - Medical AI Assistant', 'color: #8b5cf6; font-size: 16px; font-weight: bold;');
    console.log('%c💊 Advanced RAG-powered medical information system', 'color: #3b82f6; font-size: 12px;');
    initializeApp();
    attachEventListeners();
});

async function initializeApp() {
    await createNewSession();
    autoResizeTextarea();
}

// ============================================================================
// SESSION MANAGEMENT
// ============================================================================
async function createNewSession() {
    try {
        const response = await fetch(`${API_CONFIG.baseURL}${API_CONFIG.endpoints.createSession}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' }
        });

        if (!response.ok) throw new Error('Failed to create session');

        const data = await response.json();
        AppState.sessionId = data.session_id;
        elements.sessionIdDisplay.textContent = data.session_id.substring(0, 8);
        
        console.log('✅ Session created');
    } catch (error) {
        console.error('❌ Session error:', error);
        elements.sessionIdDisplay.textContent = 'Error';
    }
}

async function resetSession() {
    if (!AppState.sessionId) return;

    try {
        const response = await fetch(`${API_CONFIG.baseURL}${API_CONFIG.endpoints.reset}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ session_id: AppState.sessionId })
        });

        if (!response.ok) throw new Error('Failed to reset');

        elements.chatMessages.innerHTML = '';
        AppState.queryCount = 0;
        AppState.hasMessages = false;
        updateStats();
        showEmptyState();
        
        console.log('✅ Session reset');
    } catch (error) {
        console.error('❌ Reset error:', error);
    }
}

// ============================================================================
// CHAT FUNCTIONALITY
// ============================================================================
async function sendMessage(query) {
    if (!query || query.trim() === '' || AppState.isProcessing || !AppState.sessionId) {
        return;
    }

    // Hide empty state, show messages
    hideEmptyState();

    AppState.isProcessing = true;
    elements.userInput.value = '';
    elements.sendBtn.disabled = true;
    autoResizeTextarea();

    addUserMessage(query);
    showLoading();

    try {
        const response = await fetch(`${API_CONFIG.baseURL}${API_CONFIG.endpoints.chat}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                query: query,
                session_id: AppState.sessionId
            })
        });

        if (!response.ok) throw new Error(`HTTP ${response.status}`);

        const data = await response.json();
        hideLoading();
        addAssistantMessage(data.response, data.source);

        AppState.queryCount++;
        AppState.hasMessages = true;
        updateStats();

        console.log('✅ Query processed');
    } catch (error) {
        console.error('❌ Error:', error);
        hideLoading();
        addAssistantMessage(
            'Unable to connect to the server. Please ensure the backend is running on port 5002.',
            'ERROR'
        );
    } finally {
        AppState.isProcessing = false;
        elements.sendBtn.disabled = false;
        elements.userInput.focus();
    }
}

// ============================================================================
// UI MANAGEMENT
// ============================================================================
function hideEmptyState() {
    elements.emptyState.classList.add('hidden');
    elements.messagesContainer.classList.remove('hidden');
}

function showEmptyState() {
    elements.emptyState.classList.remove('hidden');
    elements.messagesContainer.classList.add('hidden');
}

function addUserMessage(text) {
    const messageDiv = document.createElement('div');
    messageDiv.className = 'message user';
    
    messageDiv.innerHTML = `
        <div class="message-avatar">
            <svg fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M16 7a4 4 0 11-8 0 4 4 0 018 0zM12 14a7 7 0 00-7 7h14a7 7 0 00-7-7z"/>
            </svg>
        </div>
        <div class="message-content">
            <div class="message-text">
                <p>${escapeHtml(text)}</p>
            </div>
        </div>
    `;
    
    elements.chatMessages.appendChild(messageDiv);
    scrollToBottom();
}

function addAssistantMessage(text, source = 'SYSTEM') {
    const messageDiv = document.createElement('div');
    messageDiv.className = 'message assistant';
    
    let sourceBadgeClass = 'system';
    let sourceBadgeText = 'System';
    
    if (source === 'FAISS') {
        sourceBadgeClass = 'faiss';
        sourceBadgeText = 'Database';
    } else if (source === 'Web') {
        sourceBadgeClass = 'web';
        sourceBadgeText = 'Web';
    } else if (source === 'ERROR') {
        sourceBadgeClass = 'web';
        sourceBadgeText = 'Error';
    }
    
    const formattedText = formatResponse(text);
    
    messageDiv.innerHTML = `
        <div class="message-avatar">
            <svg fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z"/>
            </svg>
        </div>
        <div class="message-content">
            <div class="message-header">
                <span class="message-name">Dr. Stitch</span>
                <span class="source-badge ${sourceBadgeClass}">${sourceBadgeText}</span>
            </div>
            <div class="message-text">
                ${formattedText}
            </div>
        </div>
    `;
    
    elements.chatMessages.appendChild(messageDiv);
    scrollToBottom();
}

function formatResponse(text) {
    let formatted = escapeHtml(text);
    formatted = formatted.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
    
    const paragraphs = formatted.split('\n\n');
    formatted = paragraphs.map(p => {
        if (p.trim().startsWith('•') || p.trim().startsWith('-')) {
            const items = p.split('\n').filter(item => item.trim());
            return '<ul>' + items.map(item => '<li>' + item.trim().replace(/^[•-]\s*/, '') + '</li>').join('') + '</ul>';
        }
        return '<p>' + p.replace(/\n/g, '<br>') + '</p>';
    }).join('');
    
    return formatted;
}

function showLoading() {
    elements.loadingIndicator.classList.remove('hidden');
    scrollToBottom();
}

function hideLoading() {
    elements.loadingIndicator.classList.add('hidden');
}

function scrollToBottom() {
    setTimeout(() => {
        if (elements.messagesContainer) {
            elements.messagesContainer.scrollTop = elements.messagesContainer.scrollHeight;
        }
    }, 100);
}

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

function updateStats() {
    elements.queryCountDisplay.textContent = AppState.queryCount;
}

function autoResizeTextarea() {
    const textarea = elements.userInput;
    textarea.style.height = 'auto';
    textarea.style.height = Math.min(textarea.scrollHeight, 200) + 'px';
}

// ============================================================================
// EXPORT
// ============================================================================
async function exportChat() {
    if (!AppState.sessionId) return;

    try {
        const response = await fetch(
            `${API_CONFIG.baseURL}${API_CONFIG.endpoints.history}?session_id=${AppState.sessionId}`,
            { method: 'GET', headers: { 'Content-Type': 'application/json' } }
        );

        if (!response.ok) throw new Error('Failed');

        const data = await response.json();
        const exportContent = {
            session_id: AppState.sessionId,
            exported_at: new Date().toISOString(),
            stats: { total_queries: AppState.queryCount },
            conversation: data.history
        };

        const blob = new Blob([JSON.stringify(exportContent, null, 2)], { type: 'application/json' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `chat-${Date.now()}.json`;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        URL.revokeObjectURL(url);

        console.log('✅ Exported');
    } catch (error) {
        console.error('❌ Export error:', error);
    }
}

// ============================================================================
// HELP MODAL
// ============================================================================
function openHelpModal() {
    elements.helpModal.classList.remove('hidden');
    document.body.style.overflow = 'hidden'; // Prevent background scrolling
    console.log('📘 Help modal opened');
}

function closeHelpModal() {
    elements.helpModal.classList.add('hidden');
    document.body.style.overflow = 'auto'; // Restore scrolling
    console.log('✅ Help modal closed');
}

// ============================================================================
// EVENT LISTENERS
// ============================================================================
function attachEventListeners() {
    elements.sendBtn.addEventListener('click', () => {
        const query = elements.userInput.value.trim();
        if (query) sendMessage(query);
    });

    elements.userInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            const query = elements.userInput.value.trim();
            if (query) sendMessage(query);
        }
    });

    elements.userInput.addEventListener('input', () => {
        autoResizeTextarea();
    });

    elements.newChatBtn.addEventListener('click', async () => {
        elements.chatMessages.innerHTML = '';
        await createNewSession();
        AppState.queryCount = 0;
        AppState.hasMessages = false;
        updateStats();
        showEmptyState();
    });

    elements.clearChatBtn.addEventListener('click', async () => {
        if (confirm('Clear chat history?')) {
            await resetSession();
        }
    });

    elements.exportBtn.addEventListener('click', () => {
        exportChat();
    });

    elements.examplePrompts.forEach(btn => {
        btn.addEventListener('click', () => {
            const query = btn.getAttribute('data-query');
            elements.userInput.value = query;
            sendMessage(query);
        });
    });

    // Help modal controls
    elements.helpBtn.addEventListener('click', () => {
        openHelpModal();
    });

    elements.closeModalBtn.addEventListener('click', () => {
        closeHelpModal();
    });

    elements.gotItBtn.addEventListener('click', () => {
        closeHelpModal();
    });

    // Close modal when clicking overlay
    elements.helpModal.addEventListener('click', (e) => {
        if (e.target === elements.helpModal || e.target.classList.contains('modal-overlay')) {
            closeHelpModal();
        }
    });

    // Close modal on Escape key
    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') {
            if (elements.helpModal && !elements.helpModal.classList.contains('hidden')) {
                closeHelpModal();
            }
            if (elements.loginModal && !elements.loginModal.classList.contains('hidden')) {
                closeLoginModal();
            }
        }
    });

    console.log('✅ Ready');
}
