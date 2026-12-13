/*
  Auto Speech Editor - browser logic (plain JavaScript, no framework).

  Flow:
    1. The user adds video files and arranges them on the timeline.
    2. "AI Auto Edit" uploads the files and settings to POST /api/edit.
    3. poll() asks GET /api/status every 1.2 s and shows the progress.
    4. When the job is ready, the result is previewed from GET /api/video
       and can be downloaded with "Download edited MP4".

  Every /api/ request must carry this session's key (see index.html).
*/

// ---- Setup --------------------------------------------------------------

// Per-session API key, written into index.html by the server.
const key = document.querySelector('meta[name="editor-key"]').content;

// Short helper: $('status') instead of document.getElementById('status').
const $ = id => document.getElementById(id);

let files = [];   // File objects, in timeline order
let busy = false; // true while a job runs: editing controls are locked
let drag = -1;    // index of the clip card being dragged, -1 when none


// ---- Timeline -------------------------------------------------------------

/**
 * Rebuild the timeline from `files`: one card per clip with its position,
 * name and ← → × buttons. Cards can also be reordered by drag and drop.
 * Called after every change to `files` or `busy`.
 */
function render() {
  $('timeline').replaceChildren();

  files.forEach((file, i) => {
    const card = document.createElement('div');
    card.className = 'clip';
    card.draggable = !busy;

    // Drag and drop reordering: remember which card is being dragged...
    card.ondragstart = () => drag = i;
    // ...allow dropping onto other cards (the default is to refuse)...
    card.ondragover = e => e.preventDefault();
    // ...and move the dragged clip to the position of the card dropped on.
    card.ondrop = e => {
      e.preventDefault();
      if (!busy && drag >= 0) {
        files.splice(i, 0, files.splice(drag, 1)[0]);
        drag = -1;
        render();
      }
    };

    // "1. interview.mp4"
    const title = document.createElement('p');
    title.textContent = (i + 1) + '. ' + file.name;
    card.append(title);

    // Buttons: move left, move right, remove.
    const actions = [
      ['←', () => { if (i > 0) [files[i - 1], files[i]] = [files[i], files[i - 1]]; }],
      ['→', () => { if (i < files.length - 1) [files[i + 1], files[i]] = [files[i], files[i + 1]]; }],
      ['×', () => files.splice(i, 1)],
    ];
    for (const [label, action] of actions) {
      const button = document.createElement('button');
      button.textContent = label;
      button.disabled = busy;
      button.onclick = () => { action(); render(); };
      card.append(button);
    }

    $('timeline').append(card);
  });
}

/** Append files (a FileList or array) to the end of the timeline. */
function add(newFiles) {
  if (!busy) {
    files.push(...newFiles);
    render();
  }
}

// Files chosen with the file picker. Clearing the input afterwards lets
// the user pick the same file again.
$('pick').onchange = e => {
  add(e.target.files);
  e.target.value = '';
};

// Files dropped onto the drop zone.
$('drop').ondragover = e => e.preventDefault();
$('drop').ondrop = e => {
  e.preventDefault();
  add(e.dataTransfer.files);
};


// ---- Server communication ----------------------------------------------

/**
 * Call the local API (path is relative to /api/) with the session key and
 * return the parsed JSON response. Throws an Error containing the
 * response text if the server answers with an error status.
 */
async function api(path, options = {}) {
  const response = await fetch('/api/' + path, {
    ...options,
    headers: { 'X-Editor-Key': key },
  });
  if (!response.ok) throw Error(await response.text());
  return response.json();
}

/** Lock or unlock the controls that must not change while a job runs. */
function setBusy(value) {
  busy = value;
  $('go').disabled = value;
  $('pick').disabled = value;
  render(); // re-enable/disable the timeline buttons and dragging
}

// "AI Auto Edit": clear the previous result, upload, then start polling.
$('go').onclick = async () => {
  if (!files.length) return alert('Add videos first.');

  setBusy(true);
  $('save').disabled = true;
  $('preview').removeAttribute('src');
  $('preview').load(); // stop and unload the old preview
  $('summary').textContent = '';
  $('cuts').replaceChildren();
  $('status').textContent = 'Uploading to local editor…';

  // Field names must match what app.py's edit() reads.
  const form = new FormData();
  files.forEach(file => form.append('videos', file));
  for (const name of ['lang', 'threshold']) form.append(name, $(name).value);
  form.append('repeats', $('repeats').checked); // sent as "true"/"false"

  try {
    await api('edit', { method: 'POST', body: form });
    poll();
  } catch (e) {
    $('status').textContent = e.message;
    setBusy(false);
  }
};

/**
 * Show the job status. While the job runs, check again in 1.2 s; when it
 * is finished, show the preview, the summary and the list of cuts.
 */
async function poll() {
  try {
    const s = await api('status');
    $('status').textContent = s.status;

    if (s.busy) {
      setTimeout(poll, 1200);
      return;
    }

    setBusy(false);
    if (s.ready) {
      // The <video> element can't send headers, so the key goes in the
      // URL; the timestamp stops the browser from showing a cached video.
      $('preview').src = '/api/video?key=' + key + '&t=' + Date.now();
      $('save').disabled = false;
      $('summary').textContent =
        `Original: ${s.original.toFixed(1)}s · Edited: ${s.edited.toFixed(1)}s`;

      // Each cut is [start, end, reason] in seconds on the joined timeline.
      for (const cut of s.cuts) {
        const line = document.createElement('p');
        line.textContent = `${cut[0].toFixed(2)}–${cut[1].toFixed(2)}s: ${cut[2]}`;
        $('cuts').append(line);
      }
    }
  } catch (e) {
    $('status').textContent = e.message;
    setBusy(false);
  }
}

// Download the result: a temporary link with ?download=1 makes the server
// send the video as an attachment named edited-video.mp4.
$('save').onclick = () => {
  const link = document.createElement('a');
  link.href = '/api/video?key=' + key + '&download=1';
  link.click();
};
