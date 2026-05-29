from flask import Flask, render_template, request, redirect, url_for, session, flash
from model import train_and_predict
import json, uuid, hashlib, os
import sqlite3
from datetime import datetime

app = Flask(__name__)
app.secret_key = 'railwayhealth2024'

track_df, model_accuracy = train_and_predict()
print(f"[Model] Accuracy={model_accuracy}%")
track_records = track_df.to_dict('records')

def _hash(pw): return hashlib.sha256(pw.encode()).hexdigest()

def _norm_segment_id(value):
    if value is None:
        return None
    s = str(value).strip()
    try:
        f = float(s)
        if f.is_integer():
            return str(int(f))
    except ValueError:
        pass
    return s

USERS = {
    'ravi@gmail.com': {'password': _hash('123456'), 'role': 'admin', 'name': 'Ravi'},
}

workers = {}   # {id: {id, name, email, password, phone}}
tasks   = {}   # {id: {id, worker_id, segment_id, priority, status, note, assigned_at, completed_at}}
DB_PATH = os.path.join(os.path.dirname(__file__), 'railway_health.db')


def _db_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with _db_conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS workers (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password TEXT NOT NULL,
                phone TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS tasks (
                id TEXT PRIMARY KEY,
                worker_id TEXT NOT NULL,
                segment_id TEXT NOT NULL,
                priority TEXT NOT NULL,
                status TEXT NOT NULL,
                note TEXT,
                assigned_at TEXT,
                completed_at TEXT
            )
        """)


def load_state():
    global workers, tasks
    workers = {}
    tasks = {}
    with _db_conn() as conn:
        for row in conn.execute("SELECT id, name, email, password, phone FROM workers"):
            workers[row['id']] = dict(row)
        for row in conn.execute("""
            SELECT id, worker_id, segment_id, priority, status, note, assigned_at, completed_at
            FROM tasks
        """):
            tasks[row['id']] = dict(row)


def persist_state():
    with _db_conn() as conn:
        conn.execute("DELETE FROM tasks")
        conn.execute("DELETE FROM workers")
        conn.executemany(
            "INSERT INTO workers (id, name, email, password, phone) VALUES (?, ?, ?, ?, ?)",
            [(w['id'], w['name'], w['email'], w['password'], w.get('phone')) for w in workers.values()],
        )
        conn.executemany(
            """
            INSERT INTO tasks (id, worker_id, segment_id, priority, status, note, assigned_at, completed_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [(t['id'], t['worker_id'], t['segment_id'], t['priority'], t['status'], t.get('note'),
              t.get('assigned_at'), t.get('completed_at')) for t in tasks.values()],
        )

def _require(role=None):
    from functools import wraps
    def deco(f):
        @wraps(f)
        def wrapper(*args, **kwargs):
            if 'user' not in session:
                flash('Please login first.', 'warning')
                return redirect(url_for('login'))
            if role and session.get('role') != role:
                flash('Access denied.', 'danger')
                return redirect(url_for('login'))
            return f(*args, **kwargs)
        return wrapper
    return deco

def get_stats():
    return {
        'total':   len(track_records),
        'good':    sum(1 for t in track_records if t['condition'] == 'Good'),
        'ok':      sum(1 for t in track_records if t['condition'] == 'OK'),
        'danger':  sum(1 for t in track_records if t['condition'] == 'Danger'),
        'accuracy': model_accuracy
    }

def worker_task_counts(wid):
    wt = [t for t in tasks.values() if t['worker_id'] == wid]
    return {
        'total':     len(wt),
        'completed': sum(1 for t in wt if t['status'] == 'Completed'),
        'in_progress': sum(1 for t in wt if t['status'] == 'In Progress'),
        'pending':   sum(1 for t in wt if t['status'] == 'Pending'),
    }


init_db()
load_state()

@app.route('/')
def index():
    stats = get_stats()
    fault_counts = {}
    cond_counts  = {'Good': stats['good'], 'OK': stats['ok'], 'Danger': stats['danger']}
    for t in track_records:
        ft = t['fault_type']
        fault_counts[ft] = fault_counts.get(ft, 0) + 1
    recent = track_records[-20:]
    return render_template('index.html',
        stats=stats,
        label_counts=json.dumps(fault_counts),
        condition_counts=json.dumps(cond_counts),
        recent=recent)

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email', '').strip().lower()
        pw    = request.form.get('password', '').strip()
        u = USERS.get(email)
        if u and u['password'] == _hash(pw):
            session['user'] = email
            session['role'] = u['role']
            session['name'] = u['name']
            flash(f'Welcome, {u["name"]}!', 'success')
            return redirect(url_for('admin_dashboard'))
        for wid, w in workers.items():
            if w['email'] == email and w['password'] == _hash(pw):
                session['user'] = wid
                session['role'] = 'worker'
                session['name'] = w['name']
                flash(f'Welcome, {w["name"]}!', 'success')
                return redirect(url_for('worker_dashboard'))
        flash('Invalid email or password.', 'danger')
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    flash('Logged out successfully.', 'info')
    return redirect(url_for('index'))

@app.route('/admin')
@_require('admin')
def admin_dashboard():
    stats = get_stats()
    task_stats = {
        'total':       len(tasks),
        'completed':   sum(1 for t in tasks.values() if t['status'] == 'Completed'),
        'pending':     sum(1 for t in tasks.values() if t['status'] == 'Pending'),
        'in_progress': sum(1 for t in tasks.values() if t['status'] == 'In Progress'),
    }
    danger_preview = [t for t in track_records if t['condition'] == 'Danger'][:10]
    return render_template('admin_dashboard.html',
        stats=stats, task_stats=task_stats, danger_preview=danger_preview)

@app.route('/admin/danger')
@_require('admin')
def admin_danger():
    danger_tracks = [t for t in track_records if t['condition'] == 'Danger']
    wlist = [{'id': wid, **w} for wid, w in workers.items()]
    return render_template('admin_danger.html', danger_tracks=danger_tracks, workers=wlist)

@app.route('/admin/assign', methods=['GET', 'POST'])
@_require('admin')
def admin_assign():
    if request.method == 'GET':
        return redirect(url_for('admin_danger'))

    wid      = request.form.get('worker_id')
    seg      = _norm_segment_id(request.form.get('segment_id'))
    priority = request.form.get('priority', 'Medium')
    note     = request.form.get('note', '')
    if wid and seg and wid in workers:
        tid = str(uuid.uuid4())[:8]
        tasks[tid] = {
            'id': tid, 'worker_id': wid, 'segment_id': seg,
            'priority': priority, 'status': 'Pending', 'note': note,
            'assigned_at': datetime.now().strftime('%Y-%m-%d %H:%M'),
            'completed_at': None
        }
        persist_state()
        flash(f'Task assigned to {workers[wid]["name"]}!', 'success')
    else:
        flash('Please select a valid worker.', 'warning')
    return redirect(url_for('admin_danger'))

@app.route('/admin/workers')
@_require('admin')
def admin_workers():
    wlist = []
    for wid, w in workers.items():
        counts = worker_task_counts(wid)
        wlist.append({**w, 'id': wid,
                      'task_count': counts['total'],
                      'completed_count': counts['completed']})
    return render_template('admin_workers.html', workers=wlist)

@app.route('/admin/workers/add', methods=['POST'])
@_require('admin')
def admin_add_worker():
    name     = request.form.get('name', '').strip()
    email    = request.form.get('email', '').strip().lower()
    password = request.form.get('password', '').strip()
    phone    = request.form.get('phone', '').strip()
    if not name or not email or not password:
        flash('Name, email and password are required.', 'danger')
        return redirect(url_for('admin_workers'))
    for w in workers.values():
        if w['email'] == email:
            flash('Email already exists.', 'danger')
            return redirect(url_for('admin_workers'))
    wid = str(uuid.uuid4())[:8]
    workers[wid] = {'id': wid, 'name': name, 'email': email,
                    'password': _hash(password), 'phone': phone}
    persist_state()
    flash(f'Worker {name} added successfully.', 'success')
    return redirect(url_for('admin_workers'))

@app.route('/admin/workers/edit/<wid>', methods=['POST'])
@_require('admin')
def admin_edit_worker(wid):
    if wid not in workers:
        flash('Worker not found.', 'danger')
        return redirect(url_for('admin_workers'))
    workers[wid]['name']  = request.form.get('name', workers[wid]['name']).strip()
    workers[wid]['phone'] = request.form.get('phone', workers[wid]['phone']).strip()
    new_pw = request.form.get('password', '').strip()
    if new_pw:
        workers[wid]['password'] = _hash(new_pw)
    persist_state()
    flash('Worker updated successfully.', 'success')
    return redirect(url_for('admin_workers'))

@app.route('/admin/workers/delete/<wid>', methods=['POST'])
@_require('admin')
def admin_delete_worker(wid):
    if wid in workers:
        name = workers[wid]['name']
        del workers[wid]
        stale_task_ids = [tid for tid, t in tasks.items() if t['worker_id'] == wid]
        for tid in stale_task_ids:
            del tasks[tid]
        persist_state()
        flash(f'Worker {name} deleted.', 'info')
    return redirect(url_for('admin_workers'))

@app.route('/admin/performance')
@_require('admin')
def admin_performance():
    perf = []
    for wid, w in workers.items():
        c = worker_task_counts(wid)
        pct = round((c['completed'] / c['total'] * 100) if c['total'] > 0 else 0, 1)
        perf.append({'name': w['name'], 'email': w['email'],
                     'total': c['total'], 'completed': c['completed'],
                     'in_progress': c['in_progress'], 'pending': c['pending'], 'pct': pct})
    chart_data = {
        'labels':    [p['name'] for p in perf],
        'completed': [p['completed'] for p in perf],
        'inprog':    [p['in_progress'] for p in perf],
        'pending':   [p['pending'] for p in perf],
    }
    total_tasks     = len(tasks)
    completed_tasks = sum(1 for t in tasks.values() if t['status'] == 'Completed')
    return render_template('admin_performance.html',
        perf=perf, chart_data=json.dumps(chart_data),
        total_workers=len(workers), total_tasks=total_tasks,
        completed_tasks=completed_tasks, pending_tasks=total_tasks - completed_tasks)

@app.route('/worker')
@_require('worker')
def worker_dashboard():
    wid = session['user']
    track_map = {}
    for t in track_records:
        key = _norm_segment_id(t.get('track_id', t.get('segment_id')))
        if key is not None:
            track_map[key] = t
    enriched = []
    for tid, t in tasks.items():
        if t['worker_id'] == wid:
            tr = track_map.get(_norm_segment_id(t['segment_id']), {})
            enriched.append({**t, 'id': tid,
                             'fault_type': tr.get('fault_type', 'N/A'),
                             'timestamp':  tr.get('timestamp', 'N/A')})
    completed = sum(1 for t in enriched if t['status'] == 'Completed')
    pending   = sum(1 for t in enriched if t['status'] == 'Pending')
    return render_template('worker_dashboard.html',
        tasks=enriched, completed=completed, pending=pending)

@app.route('/worker/task/<tid>/start', methods=['POST'])
@_require('worker')
def task_start(tid):
    if tid in tasks and tasks[tid]['worker_id'] == session['user']:
        tasks[tid]['status'] = 'In Progress'
        persist_state()
        flash('Task started!', 'success')
    return redirect(url_for('worker_dashboard'))

@app.route('/worker/task/<tid>/complete', methods=['POST'])
@_require('worker')
def task_complete(tid):
    if tid in tasks and tasks[tid]['worker_id'] == session['user']:
        tasks[tid]['status']       = 'Completed'
        tasks[tid]['completed_at'] = datetime.now().strftime('%Y-%m-%d %H:%M')
        persist_state()
        seg = _norm_segment_id(tasks[tid]['segment_id'])
        for tr in track_records:
            track_key = _norm_segment_id(tr.get('track_id', tr.get('segment_id')))
            if track_key is not None and track_key == seg:
                tr['condition']  = 'Good'
                tr['fault_type'] = 'Normal'
                break
        flash('Task completed! Track updated to Good.', 'success')
    return redirect(url_for('worker_dashboard'))

if __name__ == '__main__':
    app.run(debug=True, port=5000)
