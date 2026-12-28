"""Original robust, strict, flexible and percentage-aware numeric scorers.

Keep percentage-aware scores separate. The original robust parser deliberately
retains its recorded inability to extract some explicit percentage answers.
"""
import re
from fractions import Fraction
NUMBER = '[+-]?(?:\\d[\\d,]*(?:\\.\\d+)?|\\.\\d+)(?:/\\d+)?'


def numeric(s):
    if s is None:
        return None
    s = s.strip().replace(',', '').replace('$', '')
    try:
        return Fraction(s)
    except (ValueError, ZeroDivisionError):
        return None


def robust_extract(text):
    """Conservative, reference-independent; conflicting explicit answers rejected."""
    vals = []
    for pattern in [
        f'####\\s*\\$?({NUMBER})(?=\\s|[.!?]|$)',
        f'\\\\boxed\\s*\\{{\\s*\\$?({NUMBER})\\s*\\}}',
        f'(?i)\\b(?:final answer\\s*(?:is|:)|(?:the )?answer\\s*(?:is|:))\\s*\\$?({NUMBER})(?=\\s|[.!?]|$)',
    ]:
        vals.extend((m.group(1) for m in re.finditer(pattern, text)))
    if not vals:
        m = re.search(f'(?m)^\\s*\\$?({NUMBER})\\s*[.!]?\\s*$', text.rstrip().split('\n')[-1])
        if m:
            vals = [m.group(1)]
    parsed = {numeric(x) for x in vals}
    return str(next(iter(parsed))) if len(parsed) == 1 and None not in parsed else None


def harness_extract(cfg, text, name):
    f = next((f for f in cfg['filter_list'] if f['name'] == name))
    entry = next((x for x in f['filter'] if x['function'] == 'regex'))
    matches = re.findall(entry['regex_pattern'], text)
    if not matches:
        return None
    selected = matches[entry.get('group_select', 0)]
    if isinstance(selected, tuple):
        selected = next((v for v in selected if v), '')
    return selected.strip() or None


def harness_equal(cfg, predicted, target):
    if predicted is None:
        return False
    m = next((m for m in cfg['metric_list'] if m['metric'] == 'exact_match'))

    def norm(s):
        for p in m.get('regexes_to_ignore', []):
            s = re.sub(p, '', s)
        if m.get('ignore_case'):
            s = s.lower()
        if m.get('ignore_punctuation'):
            import string
            s = s.translate(str.maketrans('', '', string.punctuation))
        return s
    return norm(predicted) == norm(target)


def score(cfg, text, target, condition):
    strict = harness_extract(cfg, text, 'strict-match')
    flexible = harness_extract(cfg, text, 'flexible-extract')
    marker = re.search(f'####\\s*\\$?({NUMBER})', text)
    old = marker.group(1) if marker else None
    robust = robust_extract(text)
    truth = numeric(target)
    selected = old if condition == 'custom_zero' else strict
    return {
        'strict_answer': strict,
        'strict_correct': harness_equal(cfg, strict, target),
        'flexible_answer': flexible,
        'flexible_correct': harness_equal(cfg, flexible, target),
        'marker_answer': old,
        'marker_correct': old is not None and numeric(old) == truth,
        'protocol_correct': old is not None and numeric(old) == truth if condition == 'custom_zero' else harness_equal(cfg, strict, target),
        'protocol_parse_failure': selected is None,
        'robust_answer': robust,
        'robust_correct': robust is not None and numeric(robust) == truth,
        'robust_parse_failure': robust is None,
    }


def percent_score(text, target, robust_extract, numeric):
    value = robust_extract(re.sub('(?<=\\d)%(?=\\s|[.!?]|$)', '', text))
    return (value, value is not None and numeric(value) == numeric(target))
