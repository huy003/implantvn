#!/usr/bin/env python3
"""Bộ điều phối tự động (chạy trên Mac của Owner, trong Terminal hoặc launchd). Không cần mở cửa sổ agent.
Mỗi 60 s: với mỗi agent đang rảnh và enabled trong agents.json → `queue next` (nhận việc) → chạy CLI headless của agent đó
với prompt việc → trong lúc chạy tự `beat` mỗi 10 phút → xong mà agent chưa `done/ask` thì: thấy dấu hết quota → ghi QUOTA 5h
(việc tự rơi sang agent dự phòng theo prefer), không thì `ask` kèm đường dẫn log để lead xem.
Không đọc/ghi secrets. Không commit. Lead (Claude) vẫn là người duy nhất thêm việc vào QUEUE.
Chạy:  caffeinate -i python3 outputs/agent_mailbox/tools/dispatch.py      (Ctrl+C để dừng)"""
import json, os, re, subprocess, sys, threading, time, importlib.util

TOOLS = os.path.dirname(os.path.abspath(__file__))
MAILBOX = os.path.dirname(TOOLS)
REPO = os.path.dirname(os.path.dirname(MAILBOX))
LOGS = os.path.join(MAILBOX, 'logs'); os.makedirs(LOGS, exist_ok=True)
spec = importlib.util.spec_from_file_location('q', os.path.join(TOOLS, 'queue.py')); Q = importlib.util.module_from_spec(spec); spec.loader.exec_module(Q)
QUOTA_RE = re.compile(r'(quota|rate.?limit|usage limit|giới hạn sử dụng|exceeded|429|resource.?exhausted|upgrade your subscription|not eligible|verify your account|authentication required|out of credits)', re.I)

PROMPT = """Bạn là agent `{a}` của dự án ImplantVN (repo hiện tại), chạy KHÔNG người giám sát, do bộ điều phối giao.
Đọc trước: outputs/agent_mailbox/PROJECT_BRIEF.md, outputs/agent_mailbox/PROTOCOL.md, outputs/agent_mailbox/DECISIONS.md, outputs/agent_mailbox/ARCHITECT_TASK.md (dòng việc {t}), AGENTS.md, 20 dòng cuối outputs/agent_mailbox/STATE.md.
VIỆC: {t} — thư giao việc: outputs/agent_mailbox/{letter} . Đọc HẾT thư và làm đúng phạm vi thư. Việc đã được nhận sẵn cho bạn (KHÔNG chạy `queue.py next`).
Xong: ghi thư outputs/agent_mailbox/to_claude/{t}_DONE.md (≤15 dòng: kết quả, output pytest, lệnh kiểm lại, kết thúc `TIẾP: <ai> làm <gì>`) rồi chạy
  python3 outputs/agent_mailbox/tools/queue.py done --agent {a} --task {t} --note outputs/agent_mailbox/to_claude/{t}_DONE.md
Kẹt/thiếu căn cứ: ghi to_claude/{t}_ASK.md rồi `queue.py ask --agent {a} --task {t} --note <thư>`.
Luật cứng: KHÔNG chạy lệnh git ghi (checkout/switch/branch/commit/push/stash/reset/merge/rebase/restore) — nhiều agent dùng chung một thư mục làm việc; chỉ được git status/diff/log; chỉ ghi file trong dòng {t} của ARCHITECT_TASK; không xóa dữ liệu; không đọc/in secrets; không có dữ liệu bệnh nhân trong repo, prompt, log; không sửa tests/contracts/ (trừ gỡ dòng xfail của chính việc mình khi thư cho phép); không ngưỡng lâm sàng mặc định (thiếu nguồn → THAM_SO_MO); không bịa số; không tự chấm việc của chính mình; không tuyên bố kết quả synthetic là lâm sàng."""

def cfg():
    return json.load(open(os.path.join(TOOLS, 'agents.json')))

def q(*args):
    _, out = Q.once(list(args)); return out

def task_state(t):
    for x in Q.load():
        if x['task'] == t: return x
    return {}

running = {}   # agent -> (task, Popen, start, logpath)

def beater(a, t, p):
    while p.poll() is None:
        time.sleep(600)
        if p.poll() is None:
            try: q('beat', '--agent', a, '--task', t)
            except Exception: pass

def start(a, c, task):
    t, letter = task['task'], task.get('letter') or ''
    prompt = PROMPT.format(a=a, t=t, letter=letter)
    cmd = [prompt if x == '{prompt}' else x for x in c['cmd']]
    log = os.path.join(LOGS, f'{t}_{a}_{time.strftime("%Y%m%d_%H%M%S")}.log')
    fh = open(log, 'w')
    env = dict(os.environ, **c.get('env', {}))
    p = subprocess.Popen(cmd, cwd=REPO, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env)
    running[a] = (t, p, time.time(), log, fh)
    threading.Thread(target=beater, args=(a, t, p), daemon=True).start()
    with open(os.path.join(MAILBOX, 'STATE.md'), 'a') as f:
        f.write(f'- {time.strftime("%d/%m %H:%M")} dispatch: {a} bắt đầu {t} (log {os.path.relpath(log, REPO)})\n')

def finish(a):
    t, p, st, log, fh = running.pop(a); fh.close()
    x = task_state(t)
    if x.get('status') == 'CLAIMED' and x.get('claimed_by') == a:
        tail = open(log, errors='replace').read()[-4000:]
        if QUOTA_RE.search(tail):
            q('quota', '--agent', a, '--minutes', '300')
            msg = f'{a} hết quota khi làm {t} → ghi QUOTA 5h, việc mở lại cho agent dự phòng'
        else:
            q('ask', '--agent', a, '--task', t, '--note', f'dispatch: agent thoát (mã {p.returncode}) mà chưa done/ask; log {os.path.relpath(log, REPO)}')
            msg = f'{a} thoát khi làm {t} mà chưa done → ASK, lead xem log'
        with open(os.path.join(MAILBOX, 'STATE.md'), 'a') as f:
            f.write(f'- {time.strftime("%d/%m %H:%M")} dispatch: {msg}\n')

def reset_stale():
    # lúc khởi động: việc CLAIMED bởi agent của dispatcher (không còn tiến trình) → OPEN
    conf = cfg(); mine = {a for a, c in conf.items() if not a.startswith('_') and c.get('enabled')}
    with Q.locked():
        ts = Q.load(); n = 0
        for x in ts:
            if x.get('status') == 'CLAIMED' and x.get('claimed_by') in mine:
                x['status'] = 'OPEN'; x['claimed_by'] = None; x['history'].append([time.time(), 'REOPEN', 'dispatch', 'khởi động lại']); n += 1
        Q.save(ts)
    print('mở lại', n, 'việc CLAIMED cũ', flush=True)

def loop():
    print('dispatch chạy; Ctrl+C để dừng', flush=True)
    reset_stale()
    while True:
        conf = cfg()
        for a in list(running):
            t, p, st, log, fh = running[a]
            if p.poll() is not None:
                finish(a)
                continue
            st8 = task_state(t)
            if st8.get('status') != 'CLAIMED' or st8.get('claimed_by') != a:   # lead hủy/đổi việc → dừng agent
                p.terminate(); time.sleep(5)
                if p.poll() is None: p.kill()
                print(time.strftime('%H:%M'), a, '✗ dừng', t, '(lead hủy:', st8.get('status'), ')', flush=True)
                finish(a); continue
            elif time.time() - st > conf.get(a, {}).get('max_minutes', 240) * 60:
                p.terminate(); time.sleep(5); p.kill() if p.poll() is None else None; finish(a)
        for a, c in conf.items():
            if a.startswith('_') or not c.get('enabled') or a in running: continue
            try:
                task = q('next', '--agent', a)
            except Exception as e:
                print('queue lỗi', e, flush=True); task = None
            if task and task.get('status') == 'CLAIMED' and task.get('claimed_by') == a:
                print(time.strftime('%H:%M'), a, '→', task['task'], flush=True)
                start(a, c, task)
        time.sleep(60)

if __name__ == '__main__':
    try: loop()
    except KeyboardInterrupt:
        for a, (t, p, *_ ) in running.items(): p.terminate()
        print('dừng')
