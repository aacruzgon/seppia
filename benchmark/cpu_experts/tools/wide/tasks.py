"""Edit tasks: (name, source text, instruction, expected output text). The expected output is the file with the edit applied, in one ```python block."""
import re
def src(path, n): return "".join(open(path).readlines()[:n])
def block(code): return "```python\n" + code + "```"
def bench3():
    f = src("/usr/lib/python3.13/fnmatch.py", 192)
    s = src("/usr/lib/python3.13/shlex.py", 150)
    t = src("/usr/lib/python3.13/textwrap.py", 140)
    out = [
        ("fnmatch-rename", f, "Rename the function `translate` to `glob_to_regex` everywhere (definition, callers, __all__). Return the complete updated file in one ```python block, nothing else.",
         block(re.sub(r"\btranslate\b", "glob_to_regex", f))),
        ("shlex-typehints", s, "Add a docstring line 'Lexer state machine.' as the first line of the shlex class docstring and change no other line. Return the complete updated file in one ```python block, nothing else.",
         block(s.replace('class shlex:\n    "A lexical analyzer', 'class shlex:\n    "Lexer state machine. A lexical analyzer', 1))),
        ("textwrap-const", t, "Change the default `width` of TextWrapper from 70 to 80 and change nothing else. Return the complete updated file in one ```python block, nothing else.",
         block(t.replace("width=70", "width=80", 1))),
    ]
    return out
def prompt_text(code, ask):
    return ("<|im_start|>user\nHere is a file:\n```python\n" + code + "```\n\n" + ask + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")


# ---- wider synthetic edit set (for the offline simulator; also usable as bench prompts) ----
import collections, os
STDLIB = '/usr/lib/python3.13'
FILES = ['glob.py', 'getopt.py', 'bisect.py', 'heapq.py', 'colorsys.py', 'contextlib.py', 'csv.py', 'difflib.py',
         'functools.py', 'gettext.py', 'json/encoder.py', 'json/decoder.py', 'string.py', 'queue.py', 'sched.py',
         'secrets.py', 'statistics.py', 'base64.py', 'bdb.py', 'shlex.py', 'textwrap.py', 'fnmatch.py', 'tokenize.py',
         'copy.py', 'dis.py', 'ftplib.py', 'pprint.py', 'reprlib.py', 'weakref.py', 'zipapp.py']
HELPER = ('def _debug_dump(obj, *, limit=80):\n    """Return a short repr of obj for debugging."""\n'
          '    text = repr(obj)\n    if len(text) > limit:\n        text = text[:limit - 3] + "..."\n    return text\n\n\n')


def _snip(path, lo=120, hi=200):
    lines = open(path).readlines()
    n = min(len(lines), hi)
    while n < len(lines) and n < hi + 40 and lines[n - 1].strip():
        n += 1
    return ''.join(lines[:max(lo, n) if len(lines) >= lo else len(lines)])


def _edits(code):
    out = []
    names = re.findall(r'^\s*def (\w+)\(', code, re.M)
    cnt = collections.Counter(re.findall(r'\b\w+\b', code))
    multi = [n for n in names if cnt[n] >= 3 and not n.startswith('__')]
    if multi:
        n = max(multi, key=lambda x: cnt[x])
        out.append(('rename', f'Rename `{n}` to `{n}_impl` everywhere. Return the complete updated file in one ```python block, nothing else.',
                    re.sub(rf'\b{n}\b', n + '_impl', code)))
    m = re.search(r'(=\s*)(\d+)\b', code)
    if m:
        out.append(('const', f'Change the constant {m.group(2)} on the line `{code[code.rfind(chr(10), 0, m.start()) + 1:code.find(chr(10), m.end())].strip()}` to {int(m.group(2)) + 1}. Return the complete updated file in one ```python block, nothing else.',
                    code[:m.start(2)] + str(int(m.group(2)) + 1) + code[m.end(2):]))
    defs = [mm.start() for mm in re.finditer(r'^def \w+\(', code, re.M)]
    if len(defs) >= 2:
        a, b = defs[0], defs[1]
        nm = re.match(r'def (\w+)', code[a:]).group(1)
        out.append(('delete', f'Delete the function `{nm}` and change nothing else. Return the complete updated file in one ```python block, nothing else.',
                    code[:a] + code[b:]))
    imp = list(re.finditer(r'^(import|from) [^\n]+\n', code, re.M))
    if imp:
        at = imp[-1].end()
        out.append(('insert', 'Add a helper `_debug_dump(obj, *, limit=80)` after the imports that returns a repr of obj truncated to limit characters. Return the complete updated file in one ```python block, nothing else.',
                    code[:at] + '\n\n' + HELPER + code[at:]))
    if defs:
        a = defs[len(defs) // 2]
        out.append(('comment', 'Add the comment `# reviewed` on its own line above the middle top-level function. Return the complete updated file in one ```python block, nothing else.',
                    code[:a] + '# reviewed\n' + code[a:]))
    return out


def wide_set():
    tasks = []
    for f in FILES:
        path = os.path.join(STDLIB, f)
        if not os.path.exists(path):
            continue
        code = _snip(path)
        for kind, ask, new in _edits(code):
            tasks.append((f'{f}:{kind}', code, ask, block(new)))
    return tasks
