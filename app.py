"""
app.py - local web server for Auto Speech Editor (Flask).

This file only deals with the web side:

  * serving the browser UI from the web/ folder,
  * protecting the API so only the page opened by this app can use it,
  * receiving uploaded clips and starting an edit on a background thread,
  * reporting progress and serving the finished video.

All speech recognition and video processing lives in worker.py.

Run it with:  python app.py
The browser opens at http://127.0.0.1:8766. Ctrl+C stops the server.
"""

import io
import secrets
import shutil
import tempfile
import threading
import webbrowser
from pathlib import Path

from flask import Flask, abort, jsonify, request, send_file

import worker


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

HOST = '127.0.0.1'   # listen on this computer only, never on the network
PORT = 8766

# Only requests addressed to these host names are answered. This blocks
# "DNS rebinding" attacks, where a malicious website points its own domain
# at 127.0.0.1 to talk to local servers from the user's browser.
ALLOWED_HOSTS = (f'127.0.0.1:{PORT}', f'localhost:{PORT}')

# Settings the API accepts.
LANGUAGES = ('auto', 'en', 'es')     # 'auto' lets Whisper detect it
MIN_THRESHOLD, MAX_THRESHOLD = 0.5, 30

# Folder holding the browser UI (index.html, style.css, app.js). Flask
# serves its files under /web/..., e.g. /web/app.js.
WEB_DIR = Path(__file__).with_name('web')


# ---------------------------------------------------------------------------
# Shared state
# ---------------------------------------------------------------------------

app = Flask(__name__, static_folder=str(WEB_DIR), static_url_path='/web')

# Random secret created at every start. It is written into the page served
# at "/" and must accompany every /api/ request, so other websites open in
# the browser cannot drive this server.
token = secrets.token_urlsafe(24)

# Serialises job submission, so two uploads can't both start a job.
lock = threading.Lock()

# Progress of the current or last job, returned as-is by /api/status.
#   status    message shown in the browser
#   busy      True while a job is running
#   ready     True when a finished video is available
#   cuts      list of [start, end, reason] (when ready)
#   original  total length of the clips in seconds (when ready)
#   edited    length of the edited video in seconds (when ready)
state = {'status': 'Ready', 'busy': False}

# The finished MP4 (bytes), or None when there is nothing to serve.
output = None


# ---------------------------------------------------------------------------
# Background job
# ---------------------------------------------------------------------------

def report_status(message):
    """Show a progress message in the browser (via /api/status)."""
    state['status'] = message


def run_job(files, folder, language, threshold, remove_repeats):
    """Run worker.edit_video() and publish its result. Runs on a thread.

    Whatever happens, the temporary folder with the uploads and
    intermediate files is deleted and the server becomes idle again.
    """
    global output
    try:
        result = worker.edit_video(files, folder, language, threshold,
                                   remove_repeats, report_status)
        output = result.video
        state.update(status='Ready for review', cuts=result.cuts,
                     original=result.original_duration,
                     edited=result.edited_duration, ready=True)
    except Exception as error:
        state.update(status='Error: ' + str(error), ready=False)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
        state['busy'] = False


# ---------------------------------------------------------------------------
# Request checks
# ---------------------------------------------------------------------------

@app.before_request
def guard():
    """Reject requests from unexpected hosts and unauthenticated API calls.

    The API key is normally sent in the X-Editor-Key header. The <video>
    element and download links cannot set headers, so a ?key= query
    parameter is accepted too.
    """
    if request.host not in ALLOWED_HOSTS:
        abort(403)
    if (request.path.startswith('/api/')
            and request.headers.get('X-Editor-Key') != token
            and request.args.get('key') != token):
        abort(403)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get('/')
def home():
    """Serve the UI, with this session's API key filled in."""
    page = (WEB_DIR / 'index.html').read_text(encoding='utf-8')
    return page.replace('__TOKEN__', token)


@app.post('/api/edit')
def edit():
    """Receive the clips and settings, then start an edit in the background.

    Form fields:
        videos     one or more video files, in timeline order
        lang       'auto', 'en' or 'es'
        threshold  pause length in seconds (0.5 to 30)
        repeats    'true' to also remove repeated words/phrases

    Returns {"ok": true} at once; progress is read from /api/status.
    """
    global output
    with lock:
        if state['busy']:
            return jsonify(error='Already processing'), 409

        uploads = request.files.getlist('videos')
        language = request.form.get('lang', 'auto')
        threshold = float(request.form.get('threshold', 2))
        if (not uploads or language not in LANGUAGES
                or not MIN_THRESHOLD <= threshold <= MAX_THRESHOLD):
            return jsonify(error='Invalid settings'), 400

        # Save the uploads to a fresh temporary folder. Files are renamed
        # input0, input1, ... (keeping a short extension) so user-supplied
        # names never end up in paths.
        folder = tempfile.mkdtemp(prefix='speech-editor-')
        files = []
        try:
            for index, upload in enumerate(uploads):
                suffix = Path(upload.filename).suffix[:12]
                path = Path(folder) / f'input{index}{suffix}'
                upload.save(path)
                files.append(path)
        except Exception:
            shutil.rmtree(folder, ignore_errors=True)
            raise

        # Forget the previous result and start the new job.
        output = None
        state.clear()
        state.update(busy=True, ready=False, status='Starting…')
        threading.Thread(
            target=run_job,
            args=(files, folder,
                  None if language == 'auto' else language,
                  threshold,
                  request.form.get('repeats') == 'true'),
            daemon=True,   # don't keep the process alive on Ctrl+C
        ).start()
    return jsonify(ok=True)


@app.get('/api/status')
def status():
    """Return the current job state (see `state` above)."""
    return jsonify(state)


@app.get('/api/video')
def video():
    """Serve the finished video for preview, or as a download (?download=1).

    conditional=True enables HTTP range requests, so the browser's video
    player can seek.
    """
    if output is None:
        abort(404)
    return send_file(io.BytesIO(output), mimetype='video/mp4',
                     conditional=True,
                     as_attachment=request.args.get('download') == '1',
                     download_name='edited-video.mp4')


if __name__ == '__main__':
    # Open the browser shortly after start-up, once the server is listening.
    threading.Timer(1.2, lambda: webbrowser.open(f'http://{HOST}:{PORT}')).start()
    # threaded=True: status polls are answered while uploads are received.
    # use_reloader=False: don't start the app twice (and open two tabs).
    app.run(host=HOST, port=PORT, threaded=True, use_reloader=False)
