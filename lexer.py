"""Лексичний аналізатор арифметичного виразу (ЛР 1, ПЗКС).

Позиції рахуються з 0 (як у «Пам'ятці ЛР ПЗКС»). Некоректні лексеми не
зупиняють аналіз: вони повертаються з видом BAD (некоректний
ідентифікатор/константа) або UNKNOWN (невідомий символ) з поясненням.
"""
from dataclasses import dataclass

NUM, ID, OP, LP, RP, COMMA, BAD, UNKNOWN = (
    "NUM", "ID", "OP", "LP", "RP", "COMMA", "BAD", "UNKNOWN",
)

OPERATORS = "+-*/^"
BIN_DIGITS = set("01")
HEX_DIGITS = set("0123456789abcdefABCDEF")


@dataclass
class Token:
    kind: str
    text: str
    pos: int           # позиція першого символу (з 0)
    message: str = ""  # пояснення для BAD / UNKNOWN

    def __repr__(self):
        return f"{self.kind}({self.text!r}@{self.pos})"


def _is_digit(c):
    return c.isascii() and c.isdigit()


def _word_end(s, i):
    """Кінець послідовності букв/цифр/'_' (включно з нелатинськими)."""
    while i < len(s) and (s[i].isalnum() or s[i] == "_"):
        i += 1
    return i


def _scan_number(s, i):
    n = len(s)
    # двійкові та шістнадцяткові константи: 0b..., 0x...
    if s[i] == "0" and i + 1 < n and s[i + 1] in "bBxX":
        j = _word_end(s, i)
        text = s[i:j]
        body = text[2:]
        if text[1] in "bB":
            ok = bool(body) and set(body) <= BIN_DIGITS
            msg = f"Некоректна двійкова константа '{text}': дозволені лише цифри 0 і 1"
        else:
            ok = bool(body) and set(body) <= HEX_DIGITS
            msg = f"Некоректна шістнадцяткова константа '{text}': дозволені цифри 0-9 та A-F"
        return (Token(NUM, text, i) if ok else Token(BAD, text, i, msg)), j

    # десяткові: цифри та крапки
    j, dots = i, 0
    while j < n and (_is_digit(s[j]) or s[j] == "."):
        dots += s[j] == "."
        j += 1
    if j < n and (s[j].isalpha() or s[j] == "_"):   # прилипле слово
        j = _word_end(s, j)
        text = s[i:j]
        if "." in text:
            msg = f"Некоректна константа '{text}': число містить сторонні символи"
        else:
            msg = f"Некоректний ідентифікатор '{text}': не може починатися з цифри"
        return Token(BAD, text, i, msg), j
    text = s[i:j]
    if dots > 1:
        return Token(BAD, text, i, f"Зайва десяткова крапка в дробовому числі '{text}'"), j
    return Token(NUM, text, i), j


def tokenize(s):
    tokens, i, n = [], 0, len(s)
    while i < n:
        c = s[i]
        if c.isspace():
            i += 1
        elif c in OPERATORS:
            tokens.append(Token(OP, c, i)); i += 1
        elif c == "(":
            tokens.append(Token(LP, c, i)); i += 1
        elif c == ")":
            tokens.append(Token(RP, c, i)); i += 1
        elif c == ",":
            tokens.append(Token(COMMA, c, i)); i += 1
        elif _is_digit(c) or (c == "." and i + 1 < n and _is_digit(s[i + 1])):
            tok, i = _scan_number(s, i)
            tokens.append(tok)
        elif c.isalpha() or c == "_":
            j = _word_end(s, i)
            text = s[i:j]
            if all(ch.isascii() for ch in text):
                tokens.append(Token(ID, text, i))
            else:
                tokens.append(Token(BAD, text, i,
                    f"Некоректний ідентифікатор '{text}': дозволені лише "
                    "латинські літери, цифри та '_'"))
            i = j
        else:
            note = " (квадратні та фігурні дужки граматикою не підтримуються)" if c in "[]{}" else ""
            tokens.append(Token(UNKNOWN, c, i, f"Невідомий токен '{c}'{note}"))
            i += 1
    return tokens
