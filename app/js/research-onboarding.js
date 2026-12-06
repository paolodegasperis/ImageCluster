const notice = document.querySelector('[data-hf-notice]');
const intro = document.getElementById('project-intro');
const introButton = document.getElementById('show-project-intro');
const noticeKey = 'imagecluster.hfNoticeDismissed';
const introKey = 'imagecluster.introSeen';

function remembered(key) {
  try {
    return localStorage.getItem(key) === 'true';
  } catch {
    return false;
  }
}

function remember(key) {
  try {
    localStorage.setItem(key, 'true');
  } catch {
    // The active page still respects the dismissal when storage is disabled.
  }
}

if (notice) {
  notice.innerHTML = `
    <div>
      <strong>Hugging Face downloads</strong>
      <p>Downloads are currently unauthenticated. A token can raise request limits, reduce download delays, and enable access to models you have permission to use.</p>
      <a href="/models#hugging-face-token">Add a token in Settings</a>
    </div>
    <button class="btn btn-ghost btn-sm" type="button" aria-label="Dismiss Hugging Face download notice">Dismiss</button>
  `;

  let dismissed = remembered(noticeKey);
  let requestId = 0;
  async function checkToken() {
    const id = ++requestId;
    if (dismissed || remembered(noticeKey)) {
      notice.hidden = true;
      return;
    }
    try {
      const response = await fetch('/api/config/local', { cache: 'no-store' });
      if (!response.ok) return;
      const config = await response.json();
      if (id === requestId && !dismissed) notice.hidden = config.huggingface_token_configured !== false;
    } catch {
      // Unavailable settings leave the optional notice hidden.
    }
  }

  notice.querySelector('button').addEventListener('click', () => {
    dismissed = true;
    notice.hidden = true;
    remember(noticeKey);
  });
  window.addEventListener('pageshow', checkToken);
  window.addEventListener('storage', event => {
    if (event.key === noticeKey && event.newValue === 'true') {
      dismissed = true;
      notice.hidden = true;
    }
  });
}

if (intro && introButton) {
  introButton.addEventListener('click', () => intro.showModal());
  intro.addEventListener('close', () => remember(introKey));
  if (!remembered(introKey)) intro.showModal();
}
