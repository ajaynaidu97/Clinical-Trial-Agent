document.addEventListener('DOMContentLoaded', function() {
    console.log('DOM Content Loaded');

    // API Configuration
    const API_BASE_URL = window.location.origin;
    const API_ENDPOINTS = {
        query: '/api/v1/query',
        upload: '/api/v1/documents/upload',
        documents: '/api/v1/documents'
    };

    // Fallback responses
    const fallbackResponses = {
    data: "Error: Unable to retrieve or verify clinical trial data. Please check your data source and try again.",
    safety: "Error: Safety data could not be confirmed. Please ensure your input data is accurate before generating a report.",
    enrollment: "Error: Enrollment data unavailable or unverified. Please verify the source before requesting site-specific recommendations.",
    phase: "Error: Phase comparison data cannot be confirmed. Ensure your trial data is complete and accurate.",
    report: "Error: Cannot generate report because the underlying clinical trial data could not be verified.",
    default: "Error: Unable to process your query. Please provide verified clinical trial data for analysis."
    };


    let currentPanel = 'chat';
    let chart = null;
    let uploadedFiles = [];
    let attachedFiles = [];
    let sessionId = generateSessionId();

    // Initialize all components with proper error handling
    initSidebarNavigation();
    initChat();
    initFileUpload();
    initAttachmentFeature();

    function generateSessionId() {
        return 'session_' + Date.now() + '_' + Math.random().toString(36).substr(2, 9);
    }

    function initSidebarNavigation() {
        console.log('Initializing sidebar navigation...');
        const navItems = document.querySelectorAll('.nav-item');
        console.log('Found nav items:', navItems.length);

        navItems.forEach(item => {
            if (item) {
                item.addEventListener('click', function(e) {
                    e.preventDefault();
                    switchPanel(this.dataset.panel);
                });
            }
        });
    }

    function switchPanel(panelName) {
        console.log('Switching to panel:', panelName);
        document.querySelectorAll('.nav-item').forEach(i => i.classList.remove('active'));
        const activeNav = document.querySelector(`[data-panel="${panelName}"]`);
        if (activeNav) activeNav.classList.add('active');

        document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
        const activePanel = document.getElementById(`${panelName}-panel`);
        if (activePanel) activePanel.classList.add('active');

        currentPanel = panelName;
        if (panelName === 'analytics') setTimeout(initializeChart, 100);
    }

    function initChat() {
        console.log('Initializing chat...');

        const input = document.getElementById('chat-input');
        const sendBtn = document.getElementById('send-btn');

        console.log('Chat input found:', !!input);
        console.log('Send button found:', !!sendBtn);

        if (sendBtn) {
            sendBtn.addEventListener('click', function(e) {
                console.log('Send button clicked');
                e.preventDefault();
                sendMessage();
            });
        } else {
            console.error('Send button not found! Check if element ID is "send-btn"');
        }

        if (input) {
            input.addEventListener('keypress', function(e) {
                if (e.key === 'Enter') {
                    console.log('Enter key pressed');
                    e.preventDefault();
                    sendMessage();
                }
            });
        } else {
            console.error('Chat input not found! Check if element ID is "chat-input"');
        }

        showWelcomeMessages();
    }

    function initAttachmentFeature() {
        console.log('Initializing attachment feature...');

        const attachBtn = document.getElementById('attach-btn');
        const fileInput = document.getElementById('file-input');
        const clearBtn = document.getElementById('clear-files');

        console.log('Attach button found:', !!attachBtn);
        console.log('File input found:', !!fileInput);
        console.log('Clear button found:', !!clearBtn);

        if (attachBtn && fileInput) {
            attachBtn.addEventListener('click', function(e) {
                console.log('Attach button clicked');
                e.preventDefault();
                fileInput.click();
            });

            fileInput.addEventListener('change', function(e) {
                console.log('Files selected:', e.target.files.length);
                addAttachedFiles(Array.from(e.target.files));
                updateFilePreview();
            });
        } else {
            console.error('Attachment elements not found!');
        }

        if (clearBtn) {
            clearBtn.addEventListener('click', function(e) {
                console.log('Clear files clicked');
                e.preventDefault();
                attachedFiles = [];
                updateFilePreview();
            });
        }
    }

    async function sendMessage() {
        console.log('sendMessage called');

        const input = document.getElementById('chat-input');
        if (!input) {
            console.error('Cannot find chat input in sendMessage');
            return;
        }

        const text = input.value.trim();
        console.log('Message text:', text);

        if (!text && !attachedFiles.length) {
            console.log('No message or files to send');
            return;
        }

        let content = text;
        if (attachedFiles.length) {
            content += `\n\n📎 Attached: ${attachedFiles.map(f => f.name).join(', ')}`;
        }

        addMessage('user', content);
        input.value = '';

        // Handle file uploads if any
        if (attachedFiles.length > 0) {
            console.log('Processing file uploads...');
            await handleFileUploads();
        }

        attachedFiles = [];
        updateFilePreview();

        // If there is no text (user only uploaded files), do not hit query endpoint
        if (!text) {
            hideTypingIndicator();
            addMessage('agent', '✅ Files uploaded. Ask a question about the uploaded document(s).');
            return;
        }

        showTypingIndicator();

        try {
            console.log('Sending query to API...');
            const response = await sendQueryToAPI(text);
            console.log('API response:', response);

            hideTypingIndicator();

            if (response && response.success) {
                addMessage('agent', response.response);
            } else {
                addMessage('agent', 'I apologize, but I encountered an error processing your query. Please try again.');
            }
        } catch (error) {
            console.error('Error in sendMessage:', error);
            hideTypingIndicator();
            const fallbackResponse = generateFallbackResponse(text);
            console.log('Using fallback response');
            addMessage('agent', fallbackResponse);
        }
    }

    async function sendQueryToAPI(query, topK = 5) {
        console.log('Making API call to:', `${API_BASE_URL}${API_ENDPOINTS.query}`);

        const requestBody = {
            query: query,
            top_k: topK,
            session_id: sessionId
        };

        console.log('Request body:', requestBody);

        const response = await fetch(`${API_BASE_URL}${API_ENDPOINTS.query}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(requestBody)
        });

        console.log('Response status:', response.status);

        if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
        }

        const data = await response.json();
        return data;
    }

    function generateFallbackResponse(msg) {
        const m = msg.toLowerCase();
        if (m.includes('data')) return fallbackResponses.data;
        if (m.includes('safety')) return fallbackResponses.safety;
        if (m.includes('enrollment')) return fallbackResponses.enrollment;
        if (m.includes('phase')) return fallbackResponses.phase;
        if (m.includes('report')) return fallbackResponses.report;
        return fallbackResponses.default;
    }

    function addMessage(sender, text) {
        console.log('Adding message:', sender, text.substring(0, 50) + '...');

        const container = document.getElementById('chat-messages');
        if (!container) {
            console.error('Chat messages container not found!');
            return;
        }

        const msgDiv = document.createElement('div');
        msgDiv.className = `message ${sender}`;

        const timestamp = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
        const avatar = sender === 'user' ? '👤' : '🤖';

        // ✅ Markdown → HTML (with sanitization)
        const { marked } = window.marked; // grab from UMD
        const dirtyHtml = marked(text);
        const cleanHtml = DOMPurify.sanitize(dirtyHtml);

        msgDiv.innerHTML = `
            <div class="message-avatar">${avatar}</div>
            <div class="message-content">
                <div class="message-bubble">
                    <div class="message-text">${cleanHtml}</div>
                    <button class="copy-btn" onclick="copyToClipboard(this)" title="Copy message">
                        <svg width="16" height="16" viewBox="0 0 24 24" fill="none"
                             stroke="currentColor" stroke-width="2">
                            <rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect>
                            <path d="m5 15-2-2v-10c0-1.1.9-2 2-2h10l2 2"></path>
                        </svg>
                    </button>
                </div>
                <div class="message-time">${timestamp}</div>
            </div>
        `;

        container.appendChild(msgDiv);
        container.scrollTop = container.scrollHeight;
    }

    function showWelcomeMessages() {
        const msgs = [
            { text: "👋 Welcome! I'm your AI assistant for clinical trials.", delay: 500 },
            { text: "I can help analyze trial data, generate reports, compare phases, or review safety metrics. What would you like to explore?", delay: 2000 }
        ];
        msgs.forEach(m => setTimeout(() => addMessage('agent', m.text), m.delay));
    }

    function showTypingIndicator() {
        const indicator = document.getElementById('typing-indicator');
        if (indicator) indicator.classList.remove('hidden');
    }

    function hideTypingIndicator() {
        const indicator = document.getElementById('typing-indicator');
        if (indicator) indicator.classList.add('hidden');
    }

    // File handling functions
    function addAttachedFiles(files) {
        files.forEach(f => {
            if (isValidFile(f)) {
                attachedFiles.push({
                    name: f.name,
                    size: formatFileSize(f.size),
                    type: f.type,
                    file: f
                });
            }
        });
        const fileInput = document.getElementById('file-input');
        if (fileInput) fileInput.value = '';
    }

    function updateFilePreview() {
        const preview = document.getElementById('file-preview');
        const list = document.getElementById('attached-files-list');

        if (!preview || !list) return;

        if (attachedFiles.length) {
            preview.style.display = 'block';
            list.innerHTML = '';
            attachedFiles.forEach((f, idx) => {
                const div = document.createElement('div');
                div.className = 'attached-file-item';
                div.innerHTML = `
                    <span class="file-icon">${getFileIcon(f.type)}</span>
                    <span class="file-name">${f.name}</span>
                    <span class="file-size">(${f.size})</span>
                    <button class="remove-file-btn" onclick="removeAttachedFile(${idx})">×</button>
                `;
                list.appendChild(div);
            });
        } else {
            preview.style.display = 'none';
        }
    }

    async function handleFileUploads() {
    for (const fileInfo of attachedFiles) {
        try {
            const uploadResponse = await uploadDocumentToAPI(fileInfo.file);

            if (uploadResponse && uploadResponse.success) {
                console.log(`File ${fileInfo.name} uploaded successfully`);

                // Store the returned document ID in the file object
                fileInfo.documentId = uploadResponse.document_id;

                // Show a message including the document ID
                addMessage(
                    'agent',
                    `📎 Document "${fileInfo.name}" has been uploaded and is being processed. Document ID: "${uploadResponse.document_id}."`
                );

            } else {
                console.error(`Failed to upload ${fileInfo.name}`);
                addMessage('agent', `❌ Failed to upload "${fileInfo.name}". Please try again.`);
            }
        } catch (error) {
            console.error(`Error uploading ${fileInfo.name}:`, error);
            addMessage('agent', `❌ Error uploading "${fileInfo.name}".`);
        }
    }
}

    async function uploadDocumentToAPI(file) {
        const formData = new FormData();
        formData.append('file', file);

        const response = await fetch(`${API_BASE_URL}${API_ENDPOINTS.upload}`, {
            method: 'POST',
            body: formData
        });

        if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
        }

        return await response.json();
    }

    // Global functions
    window.removeAttachedFile = function(idx) {
        attachedFiles.splice(idx, 1);
        updateFilePreview();
    };

    window.copyToClipboard = function(btn) {
        const text = btn.parentElement.querySelector('.message-text').textContent;
        navigator.clipboard.writeText(text).then(() => {
            const originalHTML = btn.innerHTML;
            btn.innerHTML = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="20,6 9,17 4,12"></polyline></svg>';
            setTimeout(() => btn.innerHTML = originalHTML, 2000);
        }).catch(err => console.error('Copy failed', err));
    };

    // File utility functions
    function initFileUpload() {
        console.log('Initializing file upload...');
        const area = document.getElementById('upload-area');
        const altInput = document.getElementById('file-input-alt');

        if (area && altInput) {
            ['click', 'dragover', 'dragleave', 'drop'].forEach(evt => {
                area.addEventListener(evt, handleFileArea);
            });
            altInput.addEventListener('change', e => processFiles(Array.from(e.target.files)));
        } else {
            console.log('File upload elements not found (this is okay if not on documents panel)');
        }
    }

    function handleFileArea(e) {
        e.preventDefault();
        if (e.type === 'drop') processFiles(Array.from(e.dataTransfer.files));
        e.currentTarget.classList.toggle('dragover', e.type === 'dragover');
    }

    async function processFiles(files) {
        const validFiles = files.filter(isValidFile);
        // Process files for documents panel
        for (const file of validFiles) {
            try {
                const uploadResponse = await uploadDocumentToAPI(file);
                if (uploadResponse && uploadResponse.success) {
                    uploadedFiles.push({
                        name: file.name,
                        size: formatFileSize(file.size),
                        type: file.type,
                        uploadDate: new Date(),
                        documentId: uploadResponse.document_id,
                        status: uploadResponse.processing_status
                    });
                }
            } catch (error) {
                console.error(`Error uploading ${file.name}:`, error);
            }
        }
        updateFileList();
    }

    function isValidFile(f) {
        if (!f) return false;
        const name = (f.name || '').toLowerCase();
        const type = (f.type || '').toLowerCase();
        // Backend allows only .pdf and .csv
        const isPDF = type.includes('pdf') || name.endsWith('.pdf');
        const isCSV = type.includes('csv') || name.endsWith('.csv');
        return isPDF || isCSV;
    }

    function formatFileSize(b) {
        const k = 1024, units = ['Bytes', 'KB', 'MB', 'GB'];
        const i = Math.floor(Math.log(b) / Math.log(k));
        return (b / Math.pow(k, i)).toFixed(2) + ' ' + units[i];
    }

    function getFileIcon(type) {
        if (type && type.includes('pdf')) return '📄';
        if (type && type.includes('word')) return '📝';
        if (type && (type.includes('excel') || type.includes('sheet'))) return '📊';
        if (type && type.includes('text')) return '📋';
        return '📎';
    }

    function updateFileList() {
        const list = document.getElementById('file-list');
        if (!list) return;

        list.innerHTML = '';
        uploadedFiles.forEach((f, i) => {
            const item = document.createElement('div');
            item.className = 'file-item';
            const statusBadge = f.status
                ? `<span class="status status--${getStatusClass(f.status)}">${f.status}</span>`
                : '';
            item.innerHTML = `
                <span class="file-icon">${getFileIcon(f.type)}</span>
                <div class="file-details">
                    <p class="file-name">${f.name}</p>
                    <p class="file-size">${f.size}</p>
                    ${statusBadge}
                </div>
                <button class="btn btn--secondary" onclick="removeFile(${i})">Remove</button>
            `;
            list.appendChild(item);
        });
    }

    function getStatusClass(status) {
        switch (status) {
            case 'completed': return 'success';
            case 'processing': return 'info';
            case 'failed': return 'error';
            case 'uploaded': return 'warning';
            default: return 'info';
        }
    }

    window.removeFile = function(i) {
        uploadedFiles.splice(i, 1);
        updateFileList();
    };

    function initializeChart() {
        const ctx = document.getElementById('trials-chart');
        if (!ctx) return;

        if (chart) chart.destroy();

        const clinicalTrialData = {
            phases: [
                { name: "Phase I", trials: 12 },
                { name: "Phase II", trials: 19 },
                { name: "Phase III", trials: 7 },
                { name: "Phase IV", trials: 3 }
            ]
        };


        chart = new Chart(ctx, {
            type: 'doughnut',
            data: {
                labels: clinicalTrialData.phases.map(p => p.name),
                datasets: [{
                    data: clinicalTrialData.phases.map(p => p.trials),
                    backgroundColor: [
                        'rgba(59,130,246,0.8)',
                        'rgba(34,197,94,0.8)',
                        'rgba(249,115,22,0.8)',
                        'rgba(239,68,68,0.8)'
                    ],
                    borderColor: [
                        'rgba(59,130,246,1)',
                        'rgba(34,197,94,1)',
                        'rgba(249,115,22,1)',
                        'rgba(239,68,68,1)'
                    ],
                    borderWidth: 2
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        position: 'bottom',
                        labels: {
                            padding: 20,
                            usePointStyle: true
                        }
                    }
                }
            }
        });
    }
});