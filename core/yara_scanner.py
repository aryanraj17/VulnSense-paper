"""
yara_scanner.py
---------------
Scans code using custom YARA rules.
Returns matched rules with CWE, severity, and description.
"""

import os
import re
import tempfile
from pathlib import Path


SEVERITY_MAP = {
    'CRITICAL': 4,
    'HIGH'    : 3,
    'MEDIUM'  : 2,
    'LOW'     : 1,
    'INFO'    : 0,
}


# Rules that react to the same thing. Each group counts once as evidence.
RULE_GROUPS = {
    'CWE119_BufferOverflow_strcpy'         : 'unsafe_copy',
    'CWE120_BufferCopy_NoBoundsCheck'      : 'unsafe_copy',
    'CWE787_OOBWrite_strcpy'               : 'unsafe_copy',
    'CWE119_BufferOverflow_memcpy'         : 'memcpy_size',
    'CWE119_OffByOne_LenPlusOne'           : 'memcpy_size',
    'CWE119_OffByOne_memcpy'               : 'memcpy_size',
    'CWE190_IntegerOverflow_MallocMultiply': 'malloc_size',
    'CWE190_MallocMultiply_Direct'         : 'malloc_size',
    'CWE787_OOBWrite_memset'               : 'malloc_size',
    'CWE20_ImproperInput_FormatString'     : 'format_string',
    'CWE20_FormatString_Direct'            : 'format_string',
    'CWE416_UseAfterFree'                  : 'use_after_free',
    'CWE416_UseAfterFree_Reassign'         : 'use_after_free',
    'CWE89_SQLInjection_StringConcat'      : 'sql_injection',
    'CWE89_SQLInjection_UserInput'         : 'sql_injection',
}

# Strings and characters are matched first, so "http://..." is not taken for a comment
_COMMENT_OR_TEXT = re.compile(
    r"""
      (?P<text> R"(?P<d>[^()\\\s]{0,16})\(.*?\)(?P=d)"     # C++ raw string
              | "(?:\\.|[^"\\\n])*"                        # string
              | '(?:\\.|[^'\\\n])+'                        # character
      )
    | //(?:\\\r?\n|[^\n])*                                 # line comment
    | /\*.*?(?:\*/|\Z)                                     # block comment
    """,
    re.DOTALL | re.VERBOSE,
)


def strip_comments(code: str) -> str:
    """Blanks out C/C++ comments. Line numbers stay the same."""
    def blank(m):
        if m.group('text') is not None:
            return m.group()
        return ' ' + '\n' * m.group().count('\n')
    return _COMMENT_OR_TEXT.sub(blank, code)


def compile_rules(rules_dir: str = 'rules/custom'):
    import yara

    rule_files = {}
    for path in Path(rules_dir).rglob('*.yar'):
        rule_files[path.stem] = str(path)

    if not rule_files:
        print(f"  Warning: No .yar files found in {rules_dir}")
        return None

    print(f"  Compiled {len(rule_files)} YARA rule files")
    return yara.compile(filepaths=rule_files)


def scan_code(code: str, rules, ignore_comments: bool = True) -> list:
    if not rules:
        return []

    if ignore_comments:
        code = strip_comments(code)

    with tempfile.NamedTemporaryFile(
        mode='w', suffix='.c',
        delete=False, encoding='utf-8'
    ) as tmp:
        tmp.write(code)
        tmp_path = tmp.name

    try:
        matches = rules.match(tmp_path)
    finally:
        os.unlink(tmp_path)

    results = []
    for match in matches:
        meta        = match.meta
        cwe         = meta.get('cwe', 'Unknown')
        severity    = meta.get('severity', 'LOW')
        description = meta.get('description', '')

        matched_strings = list(set([
            s.instances[0].matched_data.decode('utf-8', errors='ignore')
            for s in match.strings
        ]))

        results.append({
            'rule'        : match.rule,
            'group'       : RULE_GROUPS.get(match.rule, match.rule),
            'cwe'         : cwe,
            'severity'    : severity,
            'severity_int': SEVERITY_MAP.get(severity, 0),
            'description' : description,
            'strings'     : matched_strings
        })

    results.sort(key=lambda x: x['severity_int'], reverse=True)
    return results


def get_highest_severity(matches: list) -> str:
    if not matches:
        return 'NONE'
    return max(matches, key=lambda x: x['severity_int'])['severity']


def format_yara_results(matches: list) -> str:
    if not matches:
        return "No YARA rules matched."

    lines = [f"YARA Scanner — {len(matches)} match(es) found:\n"]
    for i, match in enumerate(matches, 1):
        lines.append(f"  [{i}] {match['rule']}")
        lines.append(f"       CWE      : {match['cwe']}")
        lines.append(f"       Severity : {match['severity']}")
        lines.append(f"       Detail   : {match['description']}")
        if match['strings']:
            lines.append(f"       Matched  : {', '.join(match['strings'][:3])}")
        lines.append("")
    return '\n'.join(lines)


if __name__ == '__main__':
    print("Testing YARA Scanner...")
    print("=" * 50)

    rules = compile_rules('rules/custom')

    test_code = """
    void vulnerable_function(char *input) {
        char buffer[64];
        strcpy(buffer, input);

        char *ptr = malloc(100);
        memcpy(ptr, input, strlen(input));

        char query[256];
        sprintf(query, "SELECT * FROM users WHERE name = " + input);

        system(argv[1]);
    }
    """

    print("\nScanning test code...")
    matches = scan_code(test_code, rules)
    print(format_yara_results(matches))
    print(f"Highest severity: {get_highest_severity(matches)}")

    # Comments must neither trigger a rule nor switch one off
    real = 'void f(void) { char b[9]; char *p = getenv("X"); strcpy(b, p); }'
    noise = 'int f(void) { return 0; }'
    names = lambda c, **k: sorted(m['rule'] for m in scan_code(c, rules, **k))
    ok = (
        names(noise + ' // avoid strcpy(') == names(noise) == [] and
        names(noise + ' // avoid strcpy(', ignore_comments=False) != [] and
        names(real + ' /* check this, use strncpy( */') == names(real) != []
    )
    print(f"Comment test: {'PASSED' if ok else 'FAILED'}")

    # One strcpy is one piece of evidence, and fgets() is not gets()
    copy = scan_code('void f(char *s) { char b[9]; strcpy(b, s); }', rules)
    safe = scan_code('void f(FILE *h) { char b[9]; fgets(b, 9, h); }', rules)
    ok = (
        len(copy) == 3 and len({m['group'] for m in copy}) == 1 and
        'unsafe_copy' not in {m['group'] for m in safe}
    )
    print(f"Rule test: {'PASSED' if ok else 'FAILED'}")
