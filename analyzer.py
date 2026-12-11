"""Синтаксичний аналізатор арифметичного виразу на кінцевому автоматі (ЛР 1).

Автомат читає лексеми зліва направо. Пара (стан, клас лексеми) визначає
наступний стан і, за потреби, код помилки. Після помилки автомат не
зупиняється, а переходить у «відновлюваний» стан, тому всі помилки
виразу знаходяться за один прохід. Для дужок використовується стек
(елемент: тип 'g' - група, 'f' - виклик функції, та позиція дужки).
"""
from dataclasses import dataclass, field
from lexer import tokenize, NUM, ID, OP, LP, RP, COMMA, BAD, UNKNOWN

# ---------------- стани ----------------
START, OPD, OPR, LPR, FLP, ARG, FN, END = (
    "START", "OPD", "OPR", "LPR", "FLP", "ARG", "FN", "END")
# START - початок; OPD - щойно операнд або ')'; OPR - щойно оператор;
# LPR - після '(' групи; FLP - після '(' виклику функції;
# ARG - після ',' (очікується аргумент); FN - після імені функції.

# ---------------- класи входу ----------------
C_OPD, C_FUNC, C_ADD, C_MUL, C_LP, C_RP, C_COMMA, C_END = (
    "операнд", "функція", "+ -", "* / ^", "(", ")", ",", "кінець")

# ---------------- коди помилок ----------------
E_BEGIN_OP, E_BEGIN_TOK, E_EMPTY = "begin_op", "begin_tok", "empty"
E_MISSING_OP, E_DOUBLE_OP, E_UNEXP = "missing_op", "double_op", "unexpected"
E_END, E_EMPTY_GROUP, E_NOARG = "end", "empty_group", "no_arg"
E_NOARG_COMMA, E_COMMA = "no_arg_comma", "comma"

# Таблиця переходів: (стан, клас) -> (наступний стан, код помилки або None)
T = {
    (START, C_OPD): (OPD, None),
    (START, C_FUNC): (FN, None),
    (START, C_ADD): (OPR, None),               # унарний знак
    (START, C_MUL): (OPR, E_BEGIN_OP),
    (START, C_LP): (LPR, None),
    (START, C_RP): (START, E_BEGIN_TOK),
    (START, C_COMMA): (START, E_BEGIN_TOK),
    (START, C_END): (END, E_EMPTY),

    (OPD, C_OPD): (OPD, E_MISSING_OP),
    (OPD, C_FUNC): (FN, E_MISSING_OP),
    (OPD, C_ADD): (OPR, None),
    (OPD, C_MUL): (OPR, None),
    (OPD, C_LP): (LPR, E_MISSING_OP),
    (OPD, C_RP): (OPD, None),
    (OPD, C_COMMA): (ARG, None),               # перевіряється контекст у стеку
    (OPD, C_END): (END, None),

    (OPR, C_OPD): (OPD, None),
    (OPR, C_FUNC): (FN, None),
    (OPR, C_ADD): (OPR, E_DOUBLE_OP),
    (OPR, C_MUL): (OPR, E_DOUBLE_OP),
    (OPR, C_LP): (LPR, None),
    (OPR, C_RP): (OPD, E_UNEXP),
    (OPR, C_COMMA): (OPR, E_UNEXP),
    (OPR, C_END): (END, E_END),

    (LPR, C_OPD): (OPD, None),
    (LPR, C_FUNC): (FN, None),
    (LPR, C_ADD): (OPR, None),                 # унарний знак після '('
    (LPR, C_MUL): (OPR, E_UNEXP),
    (LPR, C_LP): (LPR, None),
    (LPR, C_RP): (OPD, E_EMPTY_GROUP),
    (LPR, C_COMMA): (LPR, E_UNEXP),
    (LPR, C_END): (END, E_END),

    (FLP, C_OPD): (OPD, None),
    (FLP, C_FUNC): (FN, None),
    (FLP, C_ADD): (OPR, None),
    (FLP, C_MUL): (OPR, E_UNEXP),
    (FLP, C_LP): (LPR, None),
    (FLP, C_RP): (OPD, None),                  # func() - функція без аргументів
    (FLP, C_COMMA): (ARG, E_NOARG_COMMA),
    (FLP, C_END): (END, E_END),

    (ARG, C_OPD): (OPD, None),
    (ARG, C_FUNC): (FN, None),
    (ARG, C_ADD): (OPR, None),
    (ARG, C_MUL): (OPR, E_UNEXP),
    (ARG, C_LP): (LPR, None),
    (ARG, C_RP): (OPD, E_NOARG),
    (ARG, C_COMMA): (ARG, E_NOARG_COMMA),
    (ARG, C_END): (END, E_END),

    (FN, C_LP): (FLP, None),
}


@dataclass
class Issue:
    pos: int
    kind: str       # "лексична" | "синтаксична"
    message: str

    def __str__(self):
        return f"{self.message} на позиції {self.pos}"


@dataclass
class Result:
    expr: str
    tokens: list
    issues: list = field(default_factory=list)
    trace: list = field(default_factory=list)

    @property
    def ok(self):
        return not self.issues


def _describe(prev):
    """Опис попередньої лексеми для повідомлень «після ...»."""
    if prev is None:
        return "початку виразу"
    k, t = prev.kind, prev.text
    if k == OP:
        return f"оператора '{t}'"
    if k == LP:
        return "відкриваючої дужки '('"
    if k == RP:
        return "закриваючої дужки ')'"
    if k == COMMA:
        return "коми ','"
    if k == ID and getattr(prev, "is_func", False):
        return f"імені функції '{t}'"
    return f"операнда '{t}'"


def _message(code, tok, prev):
    t = tok.text if tok else ""
    after = _describe(prev)
    what = "оператор" if tok and tok.kind == OP else "токен"
    if code == E_BEGIN_OP:
        return f"Некоректний початок виразу: оператор '{t}' не може бути першим"
    if code == E_BEGIN_TOK:
        return f"Некоректний початок виразу: токен '{t}'"
    if code == E_EMPTY:
        return "Порожній вираз"
    if code == E_MISSING_OP:
        return f"Пропущено оператор перед '{t}' після {after}"
    if code == E_DOUBLE_OP:
        return f"Неочікуваний оператор '{t}' після оператора '{prev.text}'"
    if code == E_UNEXP:
        return f"Неочікуваний {what} '{t}' після {after}"
    if code == E_END:
        return f"Некоректне завершення виразу: неочікуваний кінець виразу після {after}"
    if code == E_EMPTY_GROUP:
        return "Порожні дужки: у дужках немає виразу"
    if code == E_NOARG:
        return "Пропущено аргумент функції, знайдено ')'"
    if code == E_NOARG_COMMA:
        return "Пропущено аргумент функції, знайдено ','"
    if code == E_COMMA:
        return "Неочікуваний токен ',' поза списком аргументів функції"
    return code


def _class(tok, nxt):
    if tok.kind == ID:
        return C_FUNC if (nxt is not None and nxt.kind == LP) else C_OPD
    if tok.kind == NUM:
        return C_FUNC if (nxt is not None and nxt.kind == LP) else C_OPD
    if tok.kind == BAD:
        return C_OPD
    if tok.kind == OP:
        return C_ADD if tok.text in "+-" else C_MUL
    return {LP: C_LP, RP: C_RP, COMMA: C_COMMA}[tok.kind]


def analyze(expr: str) -> Result:
    tokens = tokenize(expr)
    res = Result(expr, tokens)

    # 1) лексичні помилки (невідомі токени, некоректні ідентифікатори/константи)
    for t in tokens:
        if t.kind in (BAD, UNKNOWN):
            res.issues.append(Issue(t.pos, "лексична", t.message))

    # невідомі токени виключаємо з потоку автомата, але пам'ятаємо про «розрив»
    stream = []
    gap_before = set()
    for t in tokens:
        if t.kind == UNKNOWN:
            gap_before.add(len(stream))
        else:
            stream.append(t)

    end_pos = len(expr.rstrip())
    state, stack, prev = START, [], None
    lex_prev = False

    for idx in range(len(stream) + 1):
        tok = stream[idx] if idx < len(stream) else None
        nxt = stream[idx + 1] if idx + 1 < len(stream) else None
        cls = C_END if tok is None else _class(tok, nxt)
        pos = end_pos if tok is None else tok.pos
        lex_err = tok is not None and tok.kind == BAD
        gap = idx in gap_before

        # число перед '(' - це «функція» з некоректним ім'ям
        if tok is not None and tok.kind == NUM and cls == C_FUNC:
            res.issues.append(Issue(pos, "синтаксична",
                f"Некоректний ідентифікатор функції '{tok.text}'"))
        if tok is not None and tok.kind == ID and cls == C_FUNC:
            tok.is_func = True

        nstate, code = T[(state, cls)]

        # кома: допустима лише всередині виклику функції
        if state == OPD and cls == C_COMMA:
            if stack and stack[-1][0] == "f":
                nstate, code = ARG, None
            else:
                nstate, code = ARG, E_COMMA   # зайву кому вважаємо роздільником

        # «пропущено аргумент функції» має сенс лише всередині виклику функції
        in_func = bool(stack) and stack[-1][0] == "f"
        if not in_func and code in (E_NOARG, E_NOARG_COMMA) and state in (ARG, FLP):
            code = E_UNEXP

        # каскадні помилки після лексичних/невідомих токенів придушуємо
        if code == E_MISSING_OP and (lex_err or lex_prev or gap):
            code = None

        msg = _message(code, tok, prev) if code else ""
        if code:
            res.issues.append(Issue(pos, "синтаксична", msg))

        # стек дужок
        if cls == C_LP:
            stack.append(("f" if state == FN else "g", pos))
        elif cls == C_RP:
            if stack:
                stack.pop()
            elif state not in (START, OPR):
                res.issues.append(Issue(pos, "синтаксична",
                    "Закриваюча дужка не має парної відкриваючої"))

        label = "END" if tok is None else repr(tok.text)
        res.trace.append((state, label, cls, nstate, msg))
        state = nstate
        lex_prev = lex_err
        if tok is not None:
            prev = tok

    for kind, p in stack:
        what = "виклику функції" if kind == "f" else "групи"
        res.issues.append(Issue(p, "синтаксична",
            f"Відкриваюча дужка ({what}) не має парної закриваючої"))

    res.issues.sort(key=lambda i: i.pos)
    return res


def mark_line(res: Result):
    """Три рядки як у «Пам'ятці»: позиції, вираз, вказівники ^ під помилками."""
    expr = res.expr
    width = max(len(expr), max((i.pos for i in res.issues), default=0) + 1)
    ruler = "".join(str(i % 10) for i in range(width))
    point = [" "] * width
    for i in res.issues:
        point[i.pos] = "^"
    return ("[pos]   " + ruler, "[expr]  " + expr, "[point] " + "".join(point).rstrip())
