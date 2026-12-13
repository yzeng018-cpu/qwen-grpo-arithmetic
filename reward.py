"""Shared answer parser, prompt templates and GRPO rewards; no GPU dependencies.

parse_answer, arithmetic_reward and prompt 'p0' are unchanged from the course starter code.
Additions (prompt variants p1-p9, rewards r1-r3) are selectable from baseline.py via
--prompt and --reward.
"""
import re
INVALID = -999999

def parse_answer(text):
    # Require exactly one explicit final marker, on the final nonempty line.
    if len(re.findall(r'(?im)^\s*FINAL\s*:', text)) != 1:
        return INVALID
    match = re.fullmatch(r'FINAL:\s*([+-]?[0-9]{1,6})', text.strip().splitlines()[-1].strip(), re.I)
    if not match:
        return INVALID
    return int(match.group(1))

def _texts(completions):
    # Conversational TRL datasets yield list-of-message completions.
    return [c[0]['content'] if isinstance(c, list) else c for c in completions]

# ---------------------------------------------------------------- rewards
def arithmetic_reward(completions, answer, **kwargs):
    """r0 (starter): 1.0 correct, 0.1 valid format but wrong, 0.0 invalid."""
    texts = _texts(completions)
    return [1.0 if parse_answer(t) == int(a) else
            0.1 if parse_answer(t) != INVALID else 0.0
            for t,a in zip(texts,answer)]

_STEP = re.compile(r'(?m)^[^\n]*=\s*[+-]?\d+\s*$')

def shows_working(text):
    """True if at least one 'expression = number' line appears before the FINAL line."""
    body = text.strip().splitlines()[:-1]
    return any(_STEP.match(line.strip()) for line in body)

def working_reward(completions, answer, **kwargs):
    """r1: r0 plus a 0.1 bonus for a valid answer that shows at least one working line."""
    texts = _texts(completions)
    base = arithmetic_reward(completions, answer)
    return [b + (0.1 if b > 0 and shows_working(t) else 0.0) for b, t in zip(base, texts)]

def length_penalty(text, free_chars=200, max_penalty=0.2):
    extra = max(0, len(text) - free_chars)
    return min(max_penalty, max_penalty * extra / free_chars)

def working_length_reward(completions, answer, **kwargs):
    """r2: r1 minus a penalty (up to 0.2) for completions longer than 200 characters."""
    texts = _texts(completions)
    return [r - length_penalty(t) for r, t in zip(working_reward(completions, answer), texts)]

def closeness_reward(completions, answer, **kwargs):
    """r3: r2 plus partial credit (up to 0.3) for wrong answers that are numerically close.
    Risky (can reward 'almost right' habits); intended as a controlled variation."""
    texts = _texts(completions)
    out = []
    for r, t, a in zip(working_length_reward(completions, answer), texts, answer):
        p, a = parse_answer(t), int(a)
        if p != INVALID and p != a:
            r += 0.3 * max(0.0, 1 - abs(p - a) / max(abs(a), 1))
        out.append(r)
    return out

REWARDS = {'r0': arithmetic_reward, 'r1': working_reward,
           'r2': working_length_reward, 'r3': closeness_reward}

# ---------------------------------------------------------------- prompts
_P1 = ('Calculate {e}. Use standard order of operations: parentheses first, then multiplication, '
       'then addition and subtraction from left to right. Work step by step: write each '
       'intermediate calculation on its own line in the form "a op b = c". '
       'End with a separate line FINAL: followed by the integer answer.')

_EX_SIMPLE = ('Example for (43 - 17) * 6:\n'
              '43 - 17 = 26\n'
              '26 * 6 = 156\n'
              'FINAL: 156')

_EX_SPLIT = ('Example for 23 * 14 - 37:\n'
             '23 * 14 = 23 * 10 + 23 * 4 = 230 + 92 = 322\n'
             '322 - 37 = 285\n'
             'FINAL: 285')

_SYS = ('You are a careful arithmetic solver. Solve the expression step by step with standard '
        'order of operations, one calculation per line in the form "a op b = c". '
        'Split a multiplication of two numbers above 10 into tens and ones. '
        'The last line must be FINAL: followed by the integer answer.\n\n' + _EX_SPLIT)

# Few-shot dialogue for p5/p6: one fixed example per question pattern in the data
# (DD+DD, DD-DD, DD*D, DD+D*D, (DD-DD)*D, DD*DD-DD). None of these expressions occurs
# in train.csv, validation.csv or test.csv.
_FS_SYS = ('Solve the arithmetic expression. Write one calculation per line, no words. '
           '{split}Last line: FINAL: <integer>')
_FS_SPLIT = [
    ('58 + 37', '58 + 37 = 95\nFINAL: 95'),
    ('91 - 36', '91 - 36 = 55\nFINAL: 55'),
    ('37 * 8', '37 * 8 = 30 * 8 + 7 * 8 = 240 + 56 = 296\nFINAL: 296'),
    ('45 + 6 * 7', '6 * 7 = 42\n45 + 42 = 87\nFINAL: 87'),
    ('(52 - 19) * 4', '52 - 19 = 33\n33 * 4 = 30 * 4 + 3 * 4 = 120 + 12 = 132\nFINAL: 132'),
    ('27 * 13 - 45', '27 * 13 = 27 * 10 + 27 * 3 = 270 + 81 = 351\n351 - 45 = 306\nFINAL: 306'),
]
_FS_PLAIN = [  # same examples, multiplications not split (p6 ablation)
    ('58 + 37', '58 + 37 = 95\nFINAL: 95'),
    ('91 - 36', '91 - 36 = 55\nFINAL: 55'),
    ('37 * 8', '37 * 8 = 296\nFINAL: 296'),
    ('45 + 6 * 7', '6 * 7 = 42\n45 + 42 = 87\nFINAL: 87'),
    ('(52 - 19) * 4', '52 - 19 = 33\n33 * 4 = 132\nFINAL: 132'),
    ('27 * 13 - 45', '27 * 13 = 351\n351 - 45 = 306\nFINAL: 306'),
]

# p7/p8: p6 examples, but only the two-digit x two-digit multiplication is split
# (by the tens and ones of the second factor). p7 keeps p6's example (clean ablation);
# p8 uses a harder example whose tens digit is not 1.
_FS_P7 = _FS_PLAIN[:5] + [('27 * 13 - 45', '27 * 13 = 27 * 10 + 27 * 3 = 270 + 81 = 351\n351 - 45 = 306\nFINAL: 306')]
_FS_P8 = _FS_PLAIN[:5] + [('68 * 47 - 39', '68 * 47 = 68 * 40 + 68 * 7 = 2720 + 476 = 3196\n3196 - 39 = 3157\nFINAL: 3157')]
_SPLIT_2x2 = 'Split a two-digit by two-digit multiplication by the tens and ones of the second number. '

# p9: p7 + carry-safe addition/subtraction. All remaining p7 errors were lost carries or
# borrows across a hundreds/thousands boundary (e.g. 1260 + 42 = 1202), so the example
# crosses both boundaries and adds/subtracts the second number one place-value part at a time.
_FS_P9 = _FS_PLAIN[:5] + [('36 * 87 - 59', '36 * 87 = 36 * 80 + 36 * 7 = 2880 + 252 = 2880 + 200 + 52 = 3080 + 52 = 3132\n'
                                           '3132 - 59 = 3132 - 50 - 9 = 3082 - 9 = 3073\nFINAL: 3073')]
_CARRY = ('When adding or subtracting with a number over 100, split the second number by place value '
          'and add or subtract one part at a time. ')

def _few_shot(expression, shots, split):
    rule = split if isinstance(split, str) else ('Split multiplications into tens and ones. ' if split else '')
    msgs = [{'role':'system','content':_FS_SYS.format(split=rule)}]
    for q, a in shots:
        msgs += [{'role':'user','content':f'Calculate {q}.'}, {'role':'assistant','content':a}]
    return msgs + [{'role':'user','content':f'Calculate {expression}.'}]

def messages(expression, prompt='p0'):
    """Fixed prompt template. The template never depends on row id or difficulty."""
    if prompt == 'p0':  # starter prompt, unchanged
        return [{'role':'user','content':f'Calculate {expression}. Use standard order of operations. Show brief working if helpful. End with a separate line FINAL: followed by the integer answer. For example: FINAL: 42'}]
    if prompt == 'p1':  # explicit step-by-step instruction
        return [{'role':'user','content':_P1.format(e=expression)}]
    if prompt == 'p2':  # p1 + one worked example
        return [{'role':'user','content':_P1.format(e=expression) + '\n\n' + _EX_SIMPLE}]
    if prompt == 'p3':  # p1 + example that splits a two-digit multiplication
        return [{'role':'user','content':_P1.format(e=expression) + ' Split a multiplication of two numbers above 10 into tens and ones.\n\n' + _EX_SPLIT}]
    if prompt == 'p4':  # instructions + example in the system prompt, bare expression as user turn
        return [{'role':'system','content':_SYS}, {'role':'user','content':f'Calculate {expression}.'}]
    if prompt == 'p5':  # short system rules + 6 few-shot turns, multiplications split
        return _few_shot(expression, _FS_SPLIT, split=True)
    if prompt == 'p6':  # same as p5 but multiplications not split (ablation)
        return _few_shot(expression, _FS_PLAIN, split=False)
    if prompt == 'p7':  # p6 + split only the 2x2-digit multiplication (same example as p6)
        return _few_shot(expression, _FS_P7, split=_SPLIT_2x2)
    if prompt == 'p8':  # p7 with a harder 2x2-digit example
        return _few_shot(expression, _FS_P8, split=_SPLIT_2x2)
    if prompt == 'p9':  # p7 + add/subtract large numbers one place-value part at a time
        return _few_shot(expression, _FS_P9, split=_SPLIT_2x2 + _CARRY)
    raise ValueError(f'unknown prompt {prompt!r}; choose from {PROMPTS}')

PROMPTS = ('p0', 'p1', 'p2', 'p3', 'p4', 'p5', 'p6', 'p7', 'p8', 'p9')

if __name__=='__main__':
    assert parse_answer('Working: 5 + 2 = 7\nFINAL: 7') == 7
    assert parse_answer('FINAL: -12') == -12
    for text in ('7','FINAL: 7\nFINAL: 8','FINAL: 7.0','FINAL: 7\nextra',''):
        assert parse_answer(text)==INVALID
    assert arithmetic_reward(['FINAL: 7','FINAL: 8','7'],[7,7,7])==[1.0,0.1,0.0]
    work = '3 + 4 = 7\nFINAL: 7'
    assert working_reward([work, 'FINAL: 7', '3 + 4 = 7\nFINAL: 8', 'x'], [7]*4) == [1.1, 1.0, 0.2, 0.0]
    assert working_length_reward(['1 = 1\n' * 100 + 'FINAL: 7'], [7])[0] < 1.1
    assert abs(closeness_reward(['FINAL: 99'], [100])[0] - (0.1 + 0.3 * 0.99)) < 1e-9
    for p in PROMPTS: assert '12 + 3' in str(messages('12 + 3', p))
    for shots in (_FS_SPLIT, _FS_PLAIN, _FS_P7, _FS_P8, _FS_P9):  # few-shot answers must be right and parseable
        for q, a in shots:
            assert parse_answer(a) == eval(q), q
            for line in a.splitlines()[:-1]:
                for part in line.split(' = ')[:-1]:
                    assert eval(part) == int(line.split(' = ')[-1]), line
    print('Parser and reward tests passed.')
