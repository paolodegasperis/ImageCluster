const $ = id => document.getElementById(id);
const api = '/api/compare';
const state = { options: null, session: null, job: null, tab: '', trial: '', rerun: null, pending: false };
let pollTimer;

function el(tag, text, props = {}) {
  const element = document.createElement(tag);
  if (text !== null && text !== undefined) element.textContent = text;
  Object.assign(element, props);
  return element;
}

function details(title, data) {
  const box = el('details');
  box.append(el('summary', title), el('pre', JSON.stringify(data, null, 2)));
  return box;
}

async function request(path, method = 'GET', body) {
  const response = await fetch(api + path, {
    method,
    headers: body === undefined ? {} : { 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const result = await response.json();
  if (!response.ok) {
    throw new Error(typeof result.detail === 'string' ? result.detail : 'Check the form fields and try again.');
  }
  return result;
}

const sessionPath = () => '/sessions/' + state.session.id;
const busy = () => state.pending || ['queued', 'running'].includes(state.job?.status);
const message = text => { $('notification').textContent = text; };
const currentTrial = () => state.session.trials.find(trial => trial.id === state.trial);
const chosen = id => [...$(id).querySelectorAll('input:checked')].map(input => input.value);
const label = (title, control) => {
  const wrapper = el('label', title);
  wrapper.append(control);
  return wrapper;
};

function setOptions(id, choices, previous = $(id).value) {
  const select = $(id);
  select.replaceChildren(...choices.map(([value, name]) => el('option', name, { value })));
  if (choices.some(([value]) => value === previous)) select.value = previous;
}

function modelLink(model) {
  return el('a', 'Model card', {
    href: '/models?model_key=' + encodeURIComponent(model.key) + '#models', target: '_blank', rel: 'noopener',
  });
}

function modelChoices(id, models, checked = []) {
  $(id).replaceChildren(...models.map(model => {
    const box = el('div', null, { className: 'eval-model' });
    const checkbox = el('input', null, {
      type: 'checkbox', value: model.key, checked: checked.includes(model.key),
      disabled: id !== 'query-models' && (!model.available || !model.cosine_compatible),
    });
    const title = el('label');
    title.append(checkbox, el('span', model.label));
    const requirements = model.missing_requirements.length
      ? 'Missing ' + model.missing_requirements.join(', ')
      : model.available ? 'Dependencies available; checkpoint may need download' : model.status;
    box.append(title, el('small', (model.tasks.join(' · ') || 'No supported image retrieval') + ' · ' + requirements),
      el('small', model.text_policy), modelLink(model));
    if (model.requires.length || model.hardware_guidance) {
      const info = el('details');
      info.append(el('summary', 'Requirements'), el('p', model.requires.join(', ')), el('p', model.hardware_guidance));
      box.append(info);
    }
    return box;
  }));
}

async function savedSessions() {
  const entries = await request('/sessions');
  setOptions('sessions', [['', 'Choose a session'], ...entries.map(item => [item.id, item.name + ' · ' + item.created_at])],
    state.session?.id);
}

function syncControls() {
  for (const id of ['search', 'prepare', 'conclusions', 'results']) {
    $(id).querySelectorAll('form button[type=submit], button[type=submit]').forEach(button => { button.disabled = busy(); });
  }
  $('open-session').disabled = state.pending;
  $('new-session').disabled = state.pending;
}

function renderProgress() {
  const running = busy();
  const job = state.job;
  const items = Object.entries(job?.models || {});
  const trial = job?.operation === 'run_trial';
  $('operation').hidden = !running;
  const modelName = key => state.session.models[key]?.label || state.options.models.find(model => model.key === key)?.label || key;
  if (running) {
    const active = items.find(([, item]) => item.status === 'running');
    const done = items.filter(([, item]) => ['completed', 'error', 'unsupported'].includes(item.status)).length;
    $('operation-title').textContent = trial ? 'Running trial…' : 'Preparing embeddings…';
    $('operation-count').textContent = items.length ? `${done} / ${items.length} models finished` : '';
    const bar = $('operation-bar');
    if (items.length && done > 0) {
      bar.max = items.length;
      bar.value = done;
    } else {
      bar.removeAttribute('value');
    }
    const phase = active ? modelName(active[0]) + ' · ' + (active[1].message || 'Processing') : job?.phase || 'Submitting request';
    if ($('operation-phase').textContent !== phase) $('operation-phase').textContent = phase;
  }

  const prepared = state.session.preparations;
  const keys = new Set([...Object.keys(state.session.models), ...items.map(([key]) => key)]);
  $('progress').replaceChildren(...[...keys].map(key => {
    const item = trial && !running ? null : job?.models[key];
    const record = prepared[key];
    const value = item?.status || record?.status || 'not prepared';
    const source = item?.source || (!(trial && running) ? record?.source : null);
    const seconds = source === 'cache' ? record?.cache_seconds : record?.generation_seconds;
    const duration = Number.isFinite(seconds) ? ' · ' + seconds.toFixed(3) + ' s' : '';
    const status = el('div', null, { className: 'eval-status' });
    const text = ({ encoded: 'Query encoded', queued: 'Queued', running: 'In progress' })[value]
      || (value === 'completed' && !(trial && running) ? 'Index ready' : displayStatus(value));
    status.append(el('strong', modelName(key)), el('span', text + (source ? ' · ' + source + duration : ''), { className: 'eval-stage' }));
    status.lastChild.dataset.status = value;
    if (item && ['running', 'encoded'].includes(value) && item.message) {
      status.append(el('small', item.message));
      if (value === 'running') {
        const bar = el('progress');
        bar.setAttribute('aria-label', modelName(key) + ': ' + item.message);
        if (item.total) {
          bar.max = item.total;
          bar.value = item.done || 0;
        }
        status.append(bar);
      }
    }
    if (record?.error && !(trial && running)) status.append(el('small', record.error));
    return status;
  }));
  syncControls();
}

function sessionModels() {
  const registered = new Set(state.options.models.map(model => model.key));
  return Object.values(state.session.models).filter(model => registered.has(model.key));
}

function refreshSession() {
  const session = state.session;
  $('setup').hidden = true;
  $('research').hidden = false;
  $('session-title').textContent = session.name;
  const folder = session.corpus.folder === '.' ? 'img' : session.corpus.folder;
  $('corpus-summary').textContent = session.corpus.images.length + ' images · ' + folder + ' · cosine similarity';
  $('preparations').textContent = JSON.stringify({ manifest: session.corpus.images, models: session.preparations }, null, 2);
  const added = state.options.models.filter(model => session.preparations[model.key]?.status !== 'completed');
  modelChoices('extra-models', added);
  const checked = chosen('query-models');
  const previous = new Set([...$('query-models').querySelectorAll('input')].map(input => input.value));
  const models = sessionModels();
  const newlyAvailable = models.map(model => model.key).filter(key => !previous.has(key));
  modelChoices('query-models', models, [...checked, ...newlyAvailable]);
  setOptions('query-image', [['', 'Select a corpus image'], ...session.corpus.images.map(image => [image.id, image.name])]);
  $('conclusion-text').value = session.conclusions;
  $('export-json').href = api + sessionPath() + '/export?format=json';
  exportLink();
  renderProgress();
  if (session.trials.length) {
    if (!session.trials.some(trial => trial.id === state.trial)) state.trial = session.trials.at(-1).id;
    setOptions('trials', [...session.trials].reverse().map(trial => [
      trial.id, trial.task + ' · ' + (trial.text || trial.image?.name || '').slice(0, 60) + ' · ' + trial.created_at,
    ]), state.trial);
    $('results').hidden = false;
    renderTrial();
  } else {
    $('results').hidden = true;
  }
}

function exportLink() {
  if (state.session) $('export-html').href = api + sessionPath() + '/export?thumbnails=' + $('thumbnails').value;
}

function thumbnail(id, external = false) {
  return api + sessionPath() + '/thumbnail/' + id + (external ? '?external=true' : '');
}

let previewRows = [];
let previewIndex = 0;

function showPreview(index) {
  previewIndex = index;
  const { row, name, description } = previewRows[index];
  $('preview-title').textContent = name;
  $('preview-image').src = thumbnail(row.id);
  $('preview-image').alt = name;
  $('preview-meta').textContent = `#${row.rank} · ${description}`;
  $('preview-prev').disabled = index === 0;
  $('preview-next').disabled = index === previewRows.length - 1;
}

function browseRanking(result, other) {
  const names = new Map(state.session.corpus.images.map(image => [image.id, image.name]));
  const ranks = new Map((other?.ranking || []).map(row => [row.id, row.rank]));
  const rows = result.ranking.map(row => ({
    row,
    name: names.get(row.id) || row.id,
    description: 'Cosine similarity ' + row.score.toFixed(6) +
      (other ? ' · Other list ' + (ranks.has(row.id) ? '#' + ranks.get(row.id) : 'outside Top-K') : ''),
  }));
  const browser = el('div', null, { className: 'eval-ranking' });
  const tools = el('div', null, { className: 'eval-actions' });
  const filter = el('input', null, { type: 'search', placeholder: 'Filter by file name' });
  const shared = el('input', null, { type: 'checkbox' });
  const list = el('ol', null, { className: 'eval-rank' + (other ? '' : ' eval-grid') });
  const previous = el('button', 'Previous', { type: 'button', className: 'btn btn-sm' });
  const next = el('button', 'Next', { type: 'button', className: 'btn btn-sm' });
  const count = el('span');
  count.setAttribute('role', 'status');
  tools.append(label('Filter results', filter));
  if (other) {
    const sharedLabel = label('Shared images only', shared);
    sharedLabel.className = 'eval-check';
    tools.append(sharedLabel);
  }
  const pager = el('div', null, { className: 'eval-actions eval-pager' });
  pager.append(previous, count, next);
  browser.append(tools, list, pager);
  const pageSize = 12;
  let page = 0;

  function render() {
    const needle = filter.value.trim().toLowerCase();
    const matches = rows.filter(({ row, name }) => name.toLowerCase().includes(needle) && (!shared.checked || ranks.has(row.id)));
    const start = page * pageSize;
    const visible = matches.slice(start, start + pageSize);
    previous.disabled = page === 0;
    next.disabled = start + pageSize >= matches.length;
    count.textContent = matches.length ? `${start + 1}–${start + visible.length} of ${matches.length} results` : 'No matching results';
    list.replaceChildren(...visible.map(({ row, name, description }, offset) => {
      const item = el('li');
      const open = el('button', null, { type: 'button', className: 'eval-result-card' });
      const image = el('img', null, { src: thumbnail(row.id), alt: '', loading: 'lazy' });
      const copy = el('span');
      copy.append(el('strong', name), el('small', description));
      open.append(el('span', '#' + row.rank, { className: 'eval-rank-badge' }), image, copy);
      open.addEventListener('click', () => {
        previewRows = matches;
        showPreview(start + offset);
        $('result-preview').showModal();
      });
      item.append(open);
      return item;
    }));
  }

  previous.onclick = () => { page--; render(); };
  next.onclick = () => { page++; render(); };
  filter.oninput = shared.onchange = () => { page = 0; render(); };
  render();
  return browser;
}

$('preview-prev').onclick = () => showPreview(previewIndex - 1);
$('preview-next').onclick = () => showPreview(previewIndex + 1);
$('result-preview').onkeydown = event => {
  if (event.key === 'ArrowLeft' && previewIndex > 0) showPreview(previewIndex - 1);
  if (event.key === 'ArrowRight' && previewIndex + 1 < previewRows.length) showPreview(previewIndex + 1);
};

const taskName = task => task === 'T2I' ? 'Text to image (T2I)' : 'Image to image (I2I)';

function disclosure(title, ...content) {
  const box = el('details', null, { className: 'eval-disclosure' });
  box.append(el('summary', title), ...content);
  return box;
}

function facts(entries) {
  const list = el('dl', null, { className: 'eval-facts' });
  for (const [label, value, hint] of entries) {
    const item = el('div');
    item.append(el('dt', label), el('dd', value));
    if (hint) item.append(el('dd', hint, { className: 'eval-fact-hint' }));
    list.append(item);
  }
  return list;
}

function candidateDetails(trial) {
  const included = trial.candidate_ids || [];
  const excluded = Object.entries(trial.candidate_exclusions || {});
  const names = new Map(state.session.corpus.images.map(image => [image.id, image.name]));
  const box = disclosure(`Candidate corpus · ${included.length} included · ${excluded.length} excluded`,
    el('p', 'These are the images shared by the models that could run this query. The visual query itself and identical files are excluded when present.'));
  const addList = (title, items) => {
    if (!items.length) return;
    const list = el('ul', null, { className: 'eval-candidate-list', tabIndex: 0 });
    list.setAttribute('aria-label', title);
    const pane = disclosure(title, list);
    pane.addEventListener('toggle', () => {
      if (pane.open && !list.childElementCount) {
        for (const [id, reason] of items) list.append(el('li', (names.get(id) || id) + (reason ? ' · ' + reason : '')));
      }
    });
    box.append(pane);
  };
  addList('Excluded images and reasons', excluded);
  addList('Included image filenames', included.map(id => [id, '']));
  return box;
}

function textTreatment(trial, treatment) {
  const unchanged = treatment.effective === trial.text;
  const text = el('div', null, { className: 'eval-effective' });
  if (!unchanged) text.append(el('p', 'Text sent to the encoder'), el('pre', treatment.effective));
  const truncation = treatment.truncated === true ? 'Yes' : treatment.truncated === false ? 'No' : 'Not recorded';
  return disclosure(unchanged ? 'Text input · original query' : 'Text input · model adaptation',
    el('p', unchanged
      ? 'This model received the original query shown above. Its tokenizer still prepares the text for inference.'
      : 'This model received the original wording with its configured text adaptation.'),
    text,
    facts([
      ['Prefix', treatment.prefix || 'None'],
      ['Tokenizer', treatment.tokenizer || 'Not recorded'],
      ['Context limit', treatment.context_tokens ? treatment.context_tokens + ' tokens' : 'Not recorded'],
      ['Truncated', truncation, 'Truncation means the encoder omitted text beyond its input limit.'],
    ]),
    ...(treatment.preprocessing ? [el('p', treatment.preprocessing)] : []));
}

function renderTrial() {
  const trial = currentTrial();
  const summary = $('trial-summary');
  const query = el('div', null, { className: 'eval-recorded-query' });
  query.append(el('h3', 'Original query'));
  if (trial.text !== null) {
    query.append(el('p', trial.text, { className: 'preserve' }));
  } else {
    query.append(el('img', null, {
      className: 'eval-query-image', alt: trial.image.name, src: thumbnail(trial.image.id, trial.image.source === 'external'),
    }), el('p', trial.image.name + (trial.image.source === 'external' ? ' · External example' : ' · Corpus example')));
  }
  if (trial.criterion) query.append(el('p', 'Relevance criterion · ' + trial.criterion, { className: 'preserve' }));
  summary.replaceChildren(query, facts([
    ['Search task', taskName(trial.task), trial.task === 'T2I' ? 'Find images from a written description.' : 'Find visually similar images from an example.'],
    ['Candidate images (N)', String(trial.n), 'Images eligible for ranking in this trial.'],
    ['Results per model (K)', String(trial.k), trial.k === trial.requested_k
      ? `Requested Top-K: ${trial.requested_k}.`
      : `Requested Top-K: ${trial.requested_k}. The candidate pool limits the effective K.`],
  ]));
  if (trial.text !== null) {
    const adapted = Object.values(trial.results).some(result => result.text_treatment && result.text_treatment.effective !== trial.text);
    summary.append(el('p', adapted
      ? 'Some models adapted the input. Open Text input in each model tab to see what the encoder received.'
      : 'See Text input in each model tab for the recorded input and tokenization.', { className: 'eval-protocol' }));
  }
  if (trial.warning) summary.append(el('p', trial.warning, { className: 'eval-warning' }));
  summary.append(candidateDetails(trial));
  const keys = Object.keys(trial.models);
  if (!keys.includes(state.tab)) state.tab = keys.find(key => trial.results[key].status === 'completed') || keys[0];
  const tabs = keys.map(key => {
    const status = trial.results[key].status;
    const button = el('button', null, { type: 'button', className: 'btn eval-model-tab', id: 'tab-' + key });
    const badge = el('span', displayStatus(status), { className: 'eval-stage' });
    badge.dataset.status = status;
    button.append(el('strong', trial.models[key].label), badge);
    button.setAttribute('aria-label', trial.models[key].label + ', ' + displayStatus(status));
    button.setAttribute('role', 'tab');
    button.setAttribute('aria-controls', 'model-panel');
    button.addEventListener('click', () => showTab(key));
    button.addEventListener('keydown', event => {
      const index = keys.indexOf(key);
      const next = { ArrowRight: (index + 1) % keys.length, ArrowLeft: (index + keys.length - 1) % keys.length,
        Home: 0, End: keys.length - 1 }[event.key];
      if (next === undefined) return;
      event.preventDefault();
      showTab(keys[next]);
      $('tab-' + keys[next]).focus();
    });
    return button;
  });
  $('tabs').replaceChildren(...tabs);
  showTab(state.tab);
  const complete = keys.filter(key => trial.results[key].status === 'completed');
  const pairs = complete.map(key => [key, trial.models[key].label]);
  setOptions('left-model', pairs);
  setOptions('right-model', pairs);
  if ($('left-model').value === $('right-model').value && complete.length > 1) {
    $('right-model').value = complete.find(key => key !== $('left-model').value);
  }
  $('jump-pair').disabled = !trial.pairs.length;
  renderPair();
}

const displayStatus = status => ({
  completed: 'Search completed', unsupported: 'Query not supported', error: 'Processing error', not_selected: 'Not selected',
}[status] || status);

function showTab(key) {
  state.tab = key;
  for (const button of $('tabs').children) {
    const active = button.id === 'tab-' + key;
    button.setAttribute('aria-selected', String(active));
    button.tabIndex = active ? 0 : -1;
  }
  const trial = currentTrial();
  const model = trial.models[key];
  const result = trial.results[key];
  const panel = $('model-panel');
  panel.setAttribute('aria-labelledby', 'tab-' + key);
  const header = el('header', null, { className: 'eval-model-header' });
  const title = el('div');
  title.append(el('h3', model.label), el('p', model.tasks.length
    ? 'Supported searches · ' + model.tasks.map(taskName).join(' and ')
    : 'This model has no registered search capability.'));
  header.append(title, modelLink(model));
  panel.replaceChildren(header);
  if (result.message && result.status !== 'completed') panel.append(el('p', result.message));
  if (result.text_treatment) panel.append(textTreatment(trial, result.text_treatment));
  if (result.preparation) panel.append(disclosure('Timing and technical record',
    el('p', 'The preparation record describes the model and corpus index. Query time includes the work needed for this search, so it can include loading the model.'),
    details('Show recorded technical data', {
      embedding_preparation: result.preparation, query_seconds: result.seconds, query_runtime: result.runtime,
    })));
  if (result.status !== 'completed') {
    panel.append(feedbackForm('Observations on this trial', result.evaluation?.notes || '', { trial_id: trial.id, model: key }));
    return;
  }
  panel.append(disclosure('How to read similarity scores',
    el('p', 'Cosine similarity ranks the candidate images within this model. A higher score means a closer match in its embedding space. Scores from different models use their own scales, and the score is not a probability of relevance.')));
  panel.append(browseRanking(result));
  const utility = el('select');
  utility.append(el('option', 'Unrated', { value: '' }), ...state.options.ratings.map((rating, i) =>
    el('option', (i + 1) + ' · ' + rating, { value: String(i + 1) })));
  utility.value = result.evaluation.dimensions.utility ?? '';
  panel.append(feedbackForm('Observations on these results', result.evaluation.notes,
    { trial_id: trial.id, model: key }, utility));
}

function renderPair() {
  const trial = currentTrial();
  const left = $('left-model').value;
  const right = $('right-model').value;
  const pair = [left, right].sort();
  const metrics = trial.pairs.find(item => item.left === pair[0] && item.right === pair[1]);
  const root = $('pair-results');
  root.replaceChildren(el('p', state.options.agreement_explanation));
  if (!metrics) {
    root.append(el('p', 'Choose two different models with completed rankings from this trial.'));
    return;
  }
  root.append(facts([
    ['Shared images', String(metrics.common), 'Images present in both rankings.'],
    ['Top-K overlap', metrics.overlap_percent.toFixed(2) + '%', 'Shared images divided by the effective K.'],
    ['Jaccard index', metrics.jaccard.toFixed(4), 'Shared images divided by the number of distinct images across both rankings.'],
  ]), disclosure('Candidate pool and minimum overlap',
    el('p', `Both rankings select ${trial.k} images from ${trial.n} candidates. Their minimum possible overlap is ${trial.minimum_overlap_percent.toFixed(2)}%.`),
    el('p', 'The minimum is positive when a ranking includes more than half of the candidate pool.')));
  if (trial.warning) root.append(el('p', trial.warning, { className: 'eval-warning' }));
  const columns = el('div', null, { className: 'eval-split' });
  for (const [key, other] of [[left, right], [right, left]]) {
    const column = el('div');
    const result = trial.results[key];
    column.append(el('h3', trial.models[key].label));
    if (result.text_treatment) {
      column.append(textTreatment(trial, result.text_treatment));
    }
    column.append(browseRanking(result, trial.results[other]));
    columns.append(column);
  }
  const notes = trial.pair_notes.find(item => item.models.every((key, index) => key === pair[index]))?.notes || '';
  root.append(columns, feedbackForm('Observations on this model pair', notes, { trial_id: trial.id, pair }));
}

function feedbackForm(title, value, target, utility) {
  const form = el('form', null, { className: 'eval-feedback' });
  const notes = el('textarea', null, { value, maxLength: 50000, rows: 2 });
  if (utility) form.append(label('Utility rating', utility));
  form.append(label(title, notes), el('button', 'Save evaluation', { type: 'submit', className: 'btn', disabled: busy() }));
  form.addEventListener('submit', event => {
    event.preventDefault();
    safely(() => saveEvaluation({ ...target, notes: notes.value, utility: utility?.value ? Number(utility.value) : null }));
  });
  return form;
}

async function saveEvaluation(data) {
  state.session = await request(sessionPath() + '/evaluation', 'PATCH', data);
  message('Saved locally.');
}

function taskMode() {
  const image = $('task').value === 'I2I';
  $('text-query').hidden = image;
  $('image-query').hidden = !image;
  $('query-text').required = !image;
}

function resetRerun() {
  state.rerun = null;
  $('reuse-image').hidden = true;
  $('clear-rerun').hidden = true;
}

function useTrial() {
  const trial = currentTrial();
  state.rerun = trial;
  $('task').value = trial.task;
  $('top-k').value = trial.requested_k;
  $('query-text').value = trial.text || '';
  $('query-image').value = trial.image?.source === 'corpus' ? trial.image.id : '';
  $('external-image').value = '';
  $('criterion').value = trial.criterion;
  $('reuse-image').hidden = trial.image?.source !== 'external';
  $('reuse-image').textContent = 'Reusing ' + (trial.image?.name || '') + ' unless a new image is selected.';
  $('clear-rerun').hidden = false;
  const selected = trial.selected_models || Object.keys(trial.results).filter(key => trial.results[key].status !== 'not_selected');
  modelChoices('query-models', sessionModels(), selected);
  taskMode();
  $('search').scrollIntoView({ block: 'start' });
  $('task').focus({ preventScroll: true });
}

function fileData(file) {
  if (file.size > 32 * 1024 * 1024) throw new Error('Choose an external query image no larger than 32 MiB.');
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.addEventListener('load', () => resolve(reader.result.split(',')[1]));
    reader.addEventListener('error', () => reject(new Error('Could not read the selected image.')));
    reader.readAsDataURL(file);
  });
}

function schedulePoll() {
  pollTimer = setTimeout(() => safely(poll), 650);
}

async function poll() {
  const id = state.session.id;
  const path = sessionPath();
  const previous = state.job;
  let job;
  try {
    job = await request(path + '/progress');
    if (state.session?.id !== id) return;
    if (['queued', 'running'].includes(job?.status)) {
      state.job = job;
      renderProgress();
      schedulePoll();
      return;
    }
    const data = await request(path);
    if (state.session?.id !== id) return;
    state.session = data.session;
    state.job = data.job;
  } catch (error) {
    if (state.session?.id !== id) return;
    $('operation-phase').textContent = 'Progress temporarily unavailable. Reconnecting…';
    schedulePoll();
    return;
  }
  const failed = Object.values(job?.models || {}).filter(item => item.status === 'error').length;
  if (previous?.operation === 'run_trial' && job?.status === 'completed') state.trial = state.session.trials.at(-1)?.id;
  refreshSession();
  message(job?.status === 'error' ? job.error : failed ? `Saved locally. ${failed} model(s) reported an error.` : 'Session saved locally.');
  if (previous?.operation === 'run_trial' && job?.status === 'completed') {
    $('results-title').focus({ preventScroll: true });
    $('results').scrollIntoView({ block: 'start' });
  }
}

async function startOperation(operation, data) {
  if (busy()) return;
  state.pending = true;
  state.job = {
    status: 'queued',
    models: Object.fromEntries(data.models.map(key => [key, { status: 'queued' }])),
    operation: operation === 'trials' ? 'run_trial' : 'prepare',
    phase: 'Submitting request',
  };
  renderProgress();
  message('');
  try {
    await request(sessionPath() + '/' + operation, 'POST', data);
  } catch (error) {
    state.job = null;
    throw error;
  } finally {
    state.pending = false;
    renderProgress();
  }
  await poll();
}

async function safely(action) {
  try {
    await action();
  } catch (error) {
    message(error.message);
  }
}

function onForm(id, action) {
  $(id).addEventListener('submit', event => {
    event.preventDefault();
    safely(action);
  });
}

async function openSession(id) {
  clearTimeout(pollTimer);
  const data = await request('/sessions/' + id);
  state.session = data.session;
  state.job = data.job;
  state.trial = '';
  state.tab = '';
  $('sessions').value = id;
  $('query-models').replaceChildren();
  $('search').reset();
  taskMode();
  history.replaceState(null, '', '?session=' + id);
  resetRerun();
  refreshSession();
  if (busy()) schedulePoll();
  message('Opened local session.');
}

$('scan').onclick = () => safely(async () => {
  const data = await request('/scan?folder=' + encodeURIComponent($('folder-path').value || $('folders').value));
  $('found').textContent = data.count + ' images found';
});
for (const id of ['folder-path', 'folders']) $(id).addEventListener('input', () => { $('found').textContent = ''; });
$('new-session').onclick = () => {
  clearTimeout(pollTimer);
  state.session = null;
  state.job = null;
  history.replaceState(null, '', location.pathname);
  $('setup').hidden = false;
  $('research').hidden = true;
  $('session-name').focus();
  message('');
};
$('open-session').onclick = () => safely(async () => {
  if (!$('sessions').value) throw new Error('Choose a saved session.');
  await openSession($('sessions').value);
});
onForm('setup', async () => {
  const models = chosen('setup-models');
  if (models.length < 2) throw new Error('Choose at least two available models.');
  const button = $('setup').querySelector('[type=submit]');
  button.disabled = true;
  button.textContent = 'Creating corpus manifest…';
  $('manifest-progress').hidden = false;
  message('Creating the corpus manifest…');
  try {
    const session = await request('/sessions', 'POST', {
      name: $('session-name').value, folder: $('folder-path').value || $('folders').value, models,
    });
    await openSession(session.id);
    await savedSessions();
    await startOperation('prepare', { models });
  } finally {
    button.disabled = false;
    button.textContent = 'Create session and prepare';
    $('manifest-progress').hidden = true;
  }
});
onForm('prepare', async () => {
  const models = chosen('extra-models');
  if (!models.length) throw new Error('Select one or more models.');
  await startOperation('prepare', { models });
});
onForm('search', async () => {
  const task = $('task').value;
  const file = $('external-image').files[0];
  const image = $('query-image').value;
  const reuse = state.rerun?.image?.source === 'external' ? state.rerun.id : '';
  const models = chosen('query-models');
  if (!models.length) throw new Error('Select at least one model to query.');
  if (task === 'I2I' && file && image) throw new Error('Select either a corpus image or an external image.');
  await startOperation('trials', {
    task, models, text: $('query-text').value, criterion: $('criterion').value, top_k: Number($('top-k').value),
    image_id: task === 'I2I' ? image : '',
    repeat_image_from: task === 'I2I' && !file && !image ? reuse : '',
    external_data: task === 'I2I' && file ? await fileData(file) : '',
    external_name: task === 'I2I' && file ? file.name : '',
    rerun_of: state.rerun?.id || null,
  });
});
onForm('conclusions', () => saveEvaluation({ conclusions: $('conclusion-text').value }));
$('clear-rerun').onclick = resetRerun;
$('rerun').onclick = useTrial;
$('jump-pair').onclick = () => {
  $('side-by-side').open = true;
  $('side-by-side').querySelector('summary').focus();
  $('side-by-side').scrollIntoView({ block: 'start' });
};
$('task').onchange = taskMode;
$('trials').onchange = () => { state.trial = $('trials').value; renderTrial(); };
$('left-model').onchange = renderPair;
$('right-model').onchange = renderPair;
$('thumbnails').onchange = exportLink;

safely(async () => {
  state.options = await request('/options');
  setOptions('folders', state.options.folders.map(folder => [folder, folder === '.' ? 'img' : 'img/' + folder]));
  modelChoices('setup-models', state.options.models);
  taskMode();
  await savedSessions();
  const open = new URLSearchParams(location.search).get('session');
  if (open) await openSession(open);
});
