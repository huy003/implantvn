"""Chỉ số quy trình (lead báo ở mốc): việc xong/giờ, tỷ lệ phải làm lại, việc theo hãng.
python3 outputs/agent_mailbox/tools/metrics.py [--since-hours 6]"""
import json, os, sys, time, collections
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H = float(sys.argv[sys.argv.index('--since-hours') + 1]) if '--since-hours' in sys.argv else 6
t0 = time.time() - H * 3600
VENDOR = {'cc': 'Claude', 'sonnet': 'Claude', 'fable': 'Claude', 'sol': 'OpenAI', 'astra': 'OpenAI'}  # còn lại (neon*, carbon*) = Gemini
done, reopen, by = 0, 0, collections.Counter()
for l in open(os.path.join(ROOT, 'QUEUE.jsonl')):
    t = json.loads(l); hs = [h for h in t.get('history', []) if h[0] >= t0]
    if any(h[1] == 'DONE' for h in hs):
        done += 1; a = [h[2] for h in hs if h[1] == 'DONE'][-1]; by[VENDOR.get(a, 'Gemini')] += 1
        if any(h[1] in ('REOPEN', 'ASK') for h in hs): reopen += 1
print(f'{H:g} giờ qua: {done} việc xong ({done / H:.1f}/giờ); phải mở lại/ASK: {reopen} ({100 * reopen / max(done, 1):.0f}%); theo hãng: {dict(by)}')
print('Lỗi do người kiểm bắt (CHƯA/SAI): xem to_claude/*_DONE.md của việc kiểm — lead đếm tay ở mốc.')
