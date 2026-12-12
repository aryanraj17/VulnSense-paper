"""
code_cleaner.py
---------------
Gives every C/C++ function the same formatting.

Comments are removed and the code is laid out again from its tokens only, so the
original spacing, indentation and line breaks cannot reach the models. The tokens
themselves (names, numbers, strings, operators) are never changed.

    from core.code_cleaner import clean_code
    clean_code("int f( int a )\n {\n   return a ; }")
"""

import re

_TOKEN = re.compile(r'''
    (?P<comment>/\*[\s\S]*?(?:\*/|\Z)|//[^\n]*)
  | (?P<newline>\n)
  | (?P<space>[^\S\n]+)
  | (?P<raw>(?:u8|[uUL])?R"(?P<delim>[^\s()\\"]{0,16})\([\s\S]*?\)(?P=delim)")
  | (?P<string>(?:u8|[uUL])?"(?:\\.|[^"\\\n])*(?:"|(?=\n)|\Z|\\(?=\n|\Z)))
  | (?P<char>[uUL]?'(?:\\.|[^'\\\n])*(?:'|(?=\n)|\Z|\\(?=\n|\Z)))
  | (?P<number>\.?\d(?:[eEpP][+-]|[\w.])*)
  | (?P<ident>[^\W\d][\w$]*|\$[\w$]*)
  | (?P<op>>>=|<<=|\.\.\.|->\*|->|\+\+|--|<<|>>|<=|>=|==|!=|&&|\|\||[-+*/%&|^]=|::|\.\*|\#\#|.)
''', re.VERBOSE)

_TYPES = {'void', 'char', 'short', 'int', 'long', 'float', 'double', 'signed', 'unsigned',
          'const', 'volatile', 'bool', 'auto', 'size_t', 'ssize_t', 'uint8_t', 'uint16_t',
          'uint32_t', 'uint64_t', 'int8_t', 'int16_t', 'int32_t', 'int64_t', 'u8', 'u16', 'u32', 'u64'}
_KEYWORDS = {'if', 'for', 'while', 'switch', 'return', 'case', 'else', 'do', 'goto', 'sizeof',
             'catch', 'throw', 'new', 'delete', 'and', 'or', 'not'}
_PREFIX = {'*', '&', '+', '-', '++', '--', '!', '~'}
_LABELS = {'case', 'default', 'public', 'private', 'protected'}


def _drop_cut_comments(code):
    """Some functions in the dataset contain the end of a comment without its start.
    Removes that leftover text, which is not code."""
    if '*/' not in code:
        return code
    code = _TOKEN.sub(lambda m: ' ' if m.lastgroup == 'comment' else m.group(), code)
    kept = []
    for line in code.split('\n'):
        cut = re.match(r'[^"\']*?\*/|\s*\*\s.*\*/', line)
        if cut:
            while kept and re.match(r'\s*\*(\s|$)', kept[-1]):
                kept.pop()
            line = line[cut.end():]
        kept.append(line)
    return '\n'.join(kept)


def tokenize(code):
    """Returns [kind, text, space_before] tokens. Comments and whitespace are dropped.
    Preprocessor lines become one 'directive' token, because they need their own line."""
    code = code.replace('\r\n', '\n').replace('\r', '\n')
    code = re.sub(r'\\[^\S\n]*\n', '', code)            # join continued lines, as a C compiler does
    code = _drop_cut_comments(code)
    out, line, directive, gap, fresh = [], [], False, False, True

    def flush():
        nonlocal line, directive
        if directive:
            out.append(['directive', _directive(line), False])
        line, directive = [], False

    for m in _TOKEN.finditer(code):
        kind, text = m.lastgroup, m.group()
        if kind in ('comment', 'space'):
            gap = True
            continue
        if kind == 'newline':
            flush()
            gap, fresh = True, True
            continue
        if kind == 'raw':                                   # multi-line string: uniform spacing inside
            kind, text = 'string', re.sub(r'\s+', ' ', text)
        elif kind in ('string', 'char'):
            text = text.rstrip()
        if fresh and text == '#':
            directive = True
        (line if directive else out).append([kind, text, gap])
        gap = fresh = False
    flush()
    return out


def _directive(tokens):
    body = tokens[1:]
    if not body:
        return '#'
    name, rest = body[0][1], body[1:]
    if name in ('include', 'import', 'error', 'warning', 'pragma'):
        return ('#' + name + ' ' + ''.join((' ' if g and i else '') + t for i, (_, t, g) in enumerate(rest))).strip()
    if name == 'define' and len(rest) > 1 and rest[1][1] == '(' and rest[1][2]:
        # "#define A (x)" and "#define A(x)" mean different things, so this space is kept
        return f'#define {rest[0][1]} {_inline(rest[1:])}'
    return ('#' + name + ' ' + _inline(rest)).strip()


def _inline(tokens):
    s = _Spacer()
    return ''.join(s.add(k, t) for k, t, _ in tokens)


class _Spacer:
    """Decides the space before each token from the neighbouring tokens only."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.kind = self.text = None
        self.glue = False           # the previous token is a prefix operator

    def add(self, kind, text, label_colon=False):
        pk, p = self.kind, self.text
        value_before = pk in ('ident', 'number', 'string', 'char') and p not in _KEYWORDS or p in (')', ']')
        pointer = text in ('*', '&') and (p in _TYPES or (p in ('*', '&') and self.glue))
        prefix = text in _PREFIX and (not value_before or pointer)

        if p is None:
            space = False
        elif self.glue:
            space = p[-1] in '+-&' and text[0] == p[-1]          # keep "- -x" apart
        elif p in ('(', '[', '.', '->', '::', '.*', '->*'):
            space = False
        elif text in (')', ']', ',', ';', '.', '->', '.*', '->*') or label_colon:
            space = False
        elif text in ('++', '--') and value_before:
            space = False
        elif text == '(':
            space = not value_before and p != '>'
        elif text == '[':
            space = not value_before
        elif text == '::':
            space = not (pk == 'ident' and p not in _KEYWORDS or p == '>')
        else:
            space = True

        self.kind, self.text, self.glue = kind, text, prefix
        return (' ' if space else '') + text


def _layout(tokens):
    lines, cur, spacer = [], [], _Spacer()
    stack, paren, start, label = [], 0, True, False         # stack: (is_initialiser, outer paren depth)

    def depth():
        return sum(not init for init, _ in stack)

    def end(level=None):
        nonlocal cur
        if cur:
            lines.append('  ' * (depth() if level is None else level) + ''.join(cur))
        cur = []
        spacer.reset()

    for i, (kind, text, _) in enumerate(tokens):
        nxt = tokens[i + 1][1] if i + 1 < len(tokens) else None
        if kind == 'directive':
            end()
            lines.append(text)
            continue
        if start:
            label = text in _LABELS or (kind == 'ident' and nxt == ':')
            start = False
        in_init = bool(stack) and stack[-1][0]

        if text == '{':
            init = in_init or spacer.text in ('=', ',', '(', 'return', ']')
            cur.append(spacer.add(kind, text))
            if not init:
                end()
                start = True
            stack.append((init, paren))
            paren = 0
        elif text == '}':
            if in_init:
                _, paren = stack.pop()
                cur.append(spacer.add(kind, text))
            else:
                end()
                if stack:
                    _, paren = stack.pop()
                cur.append(spacer.add(kind, text))
                if nxt not in (';', ',', ')', 'else', 'catch'):
                    end()
                    start = True
        else:
            colon = text == ':' and label and paren == 0
            cur.append(spacer.add(kind, text, label_colon=colon))
            if text in '([':
                paren += 1
            elif text in ')]':
                paren = max(0, paren - 1)
            if colon or (text == ';' and paren == 0 and not in_init):
                end()
                start, label = True, False
    end()
    return '\n'.join(lines)


def _signature(tokens):
    return [(k, t) for k, t, _ in tokens]


def clean_code(code):
    """Returns the function without comments and with uniform formatting."""
    if not isinstance(code, str):
        return ''
    tokens = tokenize(code)
    laid_out = _layout(tokens)
    if _signature(tokenize(laid_out)) == _signature(tokens):
        return laid_out
    # Safety net: if the neat layout would alter any token, separate tokens with plain spaces.
    parts = []
    for kind, text, _ in tokens:
        parts.append('\n' + text + '\n' if kind == 'directive' else text + ' ')
    return re.sub(r' *\n+', '\n', ''.join(parts)).strip()


_KEEP = _TYPES | _KEYWORDS | {'struct', 'union', 'enum', 'typedef', 'static', 'break', 'continue',
                              'default', 'NULL', 'nullptr', 'true', 'false', 'class', 'namespace'}


def shape(code):
    """Key that ignores names, numbers and strings. Equal keys mean near-copies."""
    out = []
    for kind, text, _ in tokenize(code):
        if kind == 'ident' and text not in _KEEP:
            text = 'I'
        elif kind in ('number', 'string', 'char'):
            text = kind[0].upper()
        elif kind == 'directive':
            text = text.split()[0]
        out.append(text)
    return ' '.join(out)
