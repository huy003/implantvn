#!/usr/bin/env python3
"""Hàng đợi việc chung Claude ⇄ Astra/Sol (Codex) ⇄ Gemini. Owner 02/12/2026 00:36: "cả 3 đọc và giao tiếp được với nhau,
Codex hết quota thì tự chuyển qua Gemini". Chỉ thư viện chuẩn. Dữ liệu: agent_mailbox/QUEUE.jsonl (1 dòng = 1 việc, ghi đè toàn file
dưới khóa thư mục .queue.lock). Agent: xem tools/agents.json (ImplantVN: cc, fable, sol, astra, carbon*, neon*, sonnet).

Lệnh:
  next --agent A          -> nhận việc kế tiếp A được phép làm (in JSON; {} nếu không có). Tự giải phóng việc bị treo.
  beat --agent A --task T -> nhịp tim (mỗi ≤ 15 phút khi đang làm)
  done --agent A --task T [--note ...]   ask --agent A --task T --note ...
  quota --agent A --minutes N            -> A báo hết quota N phút; việc A đang giữ được mở lại cho agent khác
  add --task T --letter PATH --role FIX|AUDIT|RUN|READ --prefer a,b,c [--forbid x,y] [--after T1,T2] (chỉ Claude)
  status
Luật chọn: việc OPEN, A có trong prefer, không trong forbid, các việc --after đã DONE; A phải là agent ưu tiên cao nhất CÒN DÙNG ĐƯỢC
(agent đứng trước bị quota hoặc không có nhịp tim trong 60 phút thì bỏ qua). Việc CLAIMED không có nhịp tim 45 phút → mở lại.
"""
import argparse, json, os, sys, time, contextlib, fcntl
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Q = os.path.join(ROOT, 'QUEUE.jsonl'); LOCK = os.path.join(ROOT, 'QUEUE.lock'); QD = os.path.join(ROOT, 'QUOTA')
SEEN = os.path.join(QD, 'seen.json')
STALE_TASK, STALE_AGENT = 45 * 60, 60 * 60

@contextlib.contextmanager
def locked():
    # khóa bằng flock (thư mục kết nối không cho xóa file/thư mục, nên không dùng mkdir/rmdir)
    fh = open(LOCK, 'a+')
    try:
        fcntl.flock(fh, fcntl.LOCK_EX); yield
    finally:
        fcntl.flock(fh, fcntl.LOCK_UN); fh.close()

def load():
    if not os.path.exists(Q): return []
    return [json.loads(l) for l in open(Q, encoding='utf-8') if l.strip()]

def save(ts):
    tmp = Q + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        for t in ts: f.write(json.dumps(t, ensure_ascii=False) + '\n')
    os.replace(tmp, Q)

def quota_until(a):
    p = os.path.join(QD, a + '.json')
    return json.load(open(p)).get('until', 0) if os.path.exists(p) else 0

def seen():
    try:
        return json.load(open(SEEN)) if os.path.exists(SEEN) else {}
    except (ValueError, OSError):
        return {}   # file đang ghi dở / hỏng → coi như trống, lần ghi sau sửa lại

def touch(a):
    s = seen(); s[a] = time.time(); tmp = SEEN + '.tmp'; json.dump(s, open(tmp, 'w')); os.replace(tmp, SEEN)

def usable(a, now):
    return quota_until(a) < now and now - seen().get(a, 0) < STALE_AGENT

def once(argv=None):
    p = argparse.ArgumentParser(); p.add_argument('cmd'); p.add_argument('--agent'); p.add_argument('--task'); p.add_argument('--note', default='')
    p.add_argument('--letter'); p.add_argument('--role'); p.add_argument('--prefer', default=''); p.add_argument('--forbid', default='')
    p.add_argument('--after', default=''); p.add_argument('--minutes', type=int, default=180); p.add_argument('--wait', type=int, default=0)
    a = p.parse_args(argv); now = time.time(); os.makedirs(QD, exist_ok=True)
    if a.agent: touch(a.agent)
    with locked():
        ts = load(); by = {t['task']: t for t in ts}
        for t in ts:  # giải phóng việc treo / việc của agent hết quota
            if t['status'] == 'CLAIMED' and (now - t.get('beat', 0) > STALE_TASK or quota_until(t['claimed_by']) > now):
                t['history'].append([now, 'REOPEN', t['claimed_by']]); t['status'] = 'OPEN'; t['claimed_by'] = None
        out = {}
        if a.cmd == 'add':
            assert a.task not in by, 'task exists'
            ts.append({'task': a.task, 'letter': a.letter, 'role': a.role, 'prefer': [x for x in a.prefer.split(',') if x],
                       'forbid': [x for x in a.forbid.split(',') if x], 'after': [x for x in a.after.split(',') if x],
                       'status': 'OPEN', 'claimed_by': None, 'beat': 0, 'history': [[now, 'ADD', 'claude']]}); out = ts[-1]
        elif a.cmd == 'next':
            mine = [t for t in ts if t['status'] == 'CLAIMED' and t['claimed_by'] == a.agent]
            if mine: out = mine[0]
            else:
                for t in ts:
                    if t['status'] != 'OPEN' or a.agent not in t['prefer'] or a.agent in t['forbid']: continue
                    if any(by.get(x, {}).get('status') != 'DONE' for x in t['after']): continue
                    ahead = t['prefer'][:t['prefer'].index(a.agent)]
                    if any(usable(x, now) for x in ahead): continue
                    t.update(status='CLAIMED', claimed_by=a.agent, beat=now); t['history'].append([now, 'CLAIM', a.agent]); out = t; break
        elif a.cmd in ('beat', 'done', 'ask'):
            t = by[a.task]; assert t['claimed_by'] == a.agent, 'not your task'
            t['beat'] = now
            if a.cmd != 'beat': t['status'] = 'DONE' if a.cmd == 'done' else 'ASK'; t['history'].append([now, a.cmd.upper(), a.agent, a.note])
            out = t
        elif a.cmd == 'quota':
            json.dump({'until': now + a.minutes * 60, 'at': now}, open(os.path.join(QD, a.agent + '.json'), 'w'))
            for t in ts:
                if t['status'] == 'CLAIMED' and t['claimed_by'] == a.agent:
                    t['history'].append([now, 'QUOTA_REOPEN', a.agent]); t['status'] = 'OPEN'; t['claimed_by'] = None
            out = {'quota_until': now + a.minutes * 60}
        elif a.cmd == 'status':
            out = [{k: t[k] for k in ('task', 'role', 'status', 'claimed_by', 'prefer', 'forbid', 'after')} for t in ts]
            out = {'tasks': out, 'quota': {x: quota_until(x) for x in ('astra', 'sol', 'carbon', 'carbon2', 'carbon3', 'cc', 'fable', 'neon', 'neon2', 'neon3', 'sonnet')}, 'seen': seen()}
        save(ts)
    return a, out

def main():
    # --wait N: với lệnh next, chờ TRONG tiến trình (kiểm mỗi 30 s) tới N giây cho tới khi có việc — không tốn lượt model khi rảnh
    a, out = once()
    if a.cmd == 'next' and a.wait and not out:
        end = time.time() + a.wait
        while not out and time.time() < end:
            time.sleep(30); a, out = once()
    print(json.dumps(out, ensure_ascii=False, indent=1))

if __name__ == '__main__':
    main()
