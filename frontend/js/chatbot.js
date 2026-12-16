import { getLang, t } from './i18n.js?v=6';

const CHAT_HISTORY = [];

function formatChatText(raw) {
  const esc = String(raw ?? '').replace(/[&<>"']/g, (ch) => (
    { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]
  ));
  return esc
    .replace(/^#{1,4}\s+(.+)$/gm, '<strong>$1</strong>')
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/(^|\n)[*-]\s+/g, '$1• ')
    .replace(/\*([^*\n]+)\*/g, '<em>$1</em>');
}

function appendMessage(role, text) {
  const box = document.getElementById('chat-messages');
  if (!box) return;
  const div = document.createElement('div');
  div.className = `msg ${role}`;
  if (role === 'bot') div.innerHTML = formatChatText(text);
  else div.textContent = text;
  box.appendChild(div);
  box.scrollTop = box.scrollHeight;
}

async function sendChatMessage(overrideText = null) {
  const input = document.getElementById('chat-input');
  const sendBtn = document.getElementById('chat-send');
  const text = (overrideText ?? input.value).trim();
  if (!text) return;
  if (!overrideText) input.value = '';

  appendMessage('user', text);
  const box = document.getElementById('chat-messages');
  const pending = document.createElement('div');
  pending.className = 'msg bot';
  pending.textContent = t('chat.thinking');
  box?.appendChild(pending);
  if (box) box.scrollTop = box.scrollHeight;
  sendBtn.disabled = true;

  try {
    const resp = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        message: text,
        history: CHAT_HISTORY,
        farm_context: window.__AGRIGUIDE_CONTEXT__ || null,
        language: getLang(),
      }),
    });
    const data = await resp.json();
    if (!resp.ok) {
      throw new Error('request failed');
    }
    pending.remove();
    appendMessage('bot', data.reply);
    if (!data.needs_api_key) {
      CHAT_HISTORY.push({ role: 'user', text });
      CHAT_HISTORY.push({ role: 'model', text: data.reply });
    }
  } catch {
    pending.remove();
    appendMessage('bot', t('chat.err'));
  } finally {
    sendBtn.disabled = false;
  }
}

export function initChatbot() {
  const drawer = document.getElementById('chat-drawer');
  const fab = document.getElementById('chat-fab');
  const closeBtn = document.getElementById('chat-close');
  if (!drawer || !fab || !closeBtn) return;

  const openChat = () => drawer.classList.add('open');
  fab.addEventListener('click', () => drawer.classList.toggle('open'));
  closeBtn.addEventListener('click', () => drawer.classList.remove('open'));
  document.querySelectorAll('.open-chat-btn').forEach((b) => b.addEventListener('click', openChat));

  document.getElementById('chat-send')?.addEventListener('click', () => sendChatMessage());
  document.getElementById('chat-input')?.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') sendChatMessage();
  });
  document.querySelectorAll('.chip-q').forEach((chip) => {
    chip.addEventListener('click', () => sendChatMessage(chip.textContent));
  });
}
