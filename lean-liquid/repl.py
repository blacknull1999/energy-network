"""Lean REPL wrapper: keeps Mathlib imported once per header, checks candidate theorems.
check() returns (ok, msg). ok = no error and no sorry."""
import json, os, subprocess, threading, time, select

MATHLIB = os.environ.get('MATHLIB_DIR', '/home/user/mathlib4')
REPL = os.environ.get('REPL_BIN', '/home/user/repl/.lake/build/bin/repl')
LAKE = os.path.expanduser('~/.elan/bin/lake')

class Repl:
    def __init__(self, header, max_cmds=250, heartbeats=400000):
        self.header = header
        self.max_cmds = max_cmds
        self.heartbeats = heartbeats
        self.proc = None
        self.start()

    def start(self):
        if self.proc:
            self.kill()
        self.proc = subprocess.Popen([LAKE, 'env', REPL], cwd=MATHLIB, stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self._buf = b''
        self.ncmd = 0
        r = self._send({'cmd': self.header}, timeout=600)
        if r is None or 'env' not in r:
            raise RuntimeError(f'header failed: {r}')
        errs = [m for m in r.get('messages', []) if m.get('severity') == 'error']
        if errs:
            raise RuntimeError(f'header error: {errs[:2]}')
        self.env = r['env']

    def kill(self):
        try:
            self.proc.kill(); self.proc.wait(5)
        except Exception:
            pass
        self.proc = None

    def _send(self, obj, timeout):
        self.proc.stdin.write(json.dumps(obj, ensure_ascii=False) + '\n\n')
        self.proc.stdin.flush()
        fd = self.proc.stdout.fileno()
        t0 = time.time()
        while True:
            # a response is a JSON object terminated by a blank line
            k = self._buf.find(b'\n\n')
            if k >= 0:
                chunk, self._buf = self._buf[:k], self._buf[k + 2:]
                if chunk.strip():
                    try:
                        return json.loads(chunk.decode('utf-8', 'replace'))
                    except json.JSONDecodeError:
                        pass
                continue
            left = timeout - (time.time() - t0)
            if left <= 0:
                return None
            rl, _, _ = select.select([fd], [], [], left)
            if not rl:
                return None
            data = os.read(fd, 1 << 16)
            if not data:
                return None
            self._buf += data

    def check(self, theorem_text, timeout=60, heartbeats=None):
        if self.ncmd >= self.max_cmds:
            self.start()
        self.ncmd += 1
        cmd = f'set_option maxHeartbeats {heartbeats or self.heartbeats} in\n' + theorem_text
        r = self._send({'cmd': cmd, 'env': self.env}, timeout)
        if r is None:
            self.start()
            return False, 'timeout'
        if 'message' in r and 'messages' not in r and 'env' not in r:
            return False, r['message'][:300]
        msgs = r.get('messages', [])
        errs = [m['data'] for m in msgs if m.get('severity') == 'error']
        if errs:
            return False, errs[0][:300]
        if any('sorry' in m.get('data', '') for m in msgs):
            return False, 'sorry'
        if 'sorries' in r:
            return False, 'sorry'
        return True, ''
