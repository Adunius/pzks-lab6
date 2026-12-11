"""Рекурсивний парсер виразу -> «сире» дерево (ЛР 2).

Граматика (пріоритети від нижчого до вищого):
    вираз  := [+|-] доданок { (+|-) доданок }   (знак стосується першого доданка)
    доданок:= степінь { (*|/) степінь }
    степінь:= атом [ ^ степінь ]                (права асоціативність)
    атом   := число | ім'я | ім'я "(" [вираз {"," вираз}] ")" | "(" вираз ")"
Вхід вже перевірено аналізатором з ЛР 1, тому помилок структури тут не очікуємо.
"""
from fractions import Fraction
from lexer import tokenize, NUM, ID, OP, LP, RP, COMMA
from nodes import Const, Var, Func, Pow, RawSum, RawProd


class ParseError(Exception):
    pass


def parse_number(text):
    low = text.lower()
    if low.startswith("0b"):
        return Fraction(int(low[2:], 2))
    if low.startswith("0x"):
        return Fraction(int(low[2:], 16))
    return Fraction(text)


class Parser:
    def __init__(self, tokens):
        self.t = tokens
        self.i = 0

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def next(self):
        tok = self.peek()
        if tok is None:
            raise ParseError("неочікуваний кінець виразу")
        self.i += 1
        return tok

    def is_op(self, chars):
        tok = self.peek()
        return tok is not None and tok.kind == OP and tok.text in chars

    def expect(self, kind):
        tok = self.next()
        if tok.kind != kind:
            raise ParseError(f"очікувалось {kind}, знайдено {tok.text!r}")
        return tok

    def parse(self):
        node = self.expr()
        if self.peek() is not None:
            raise ParseError(f"зайва лексема {self.peek().text!r}")
        return node

    def expr(self):
        start = self.peek().pos
        sign = 1
        if self.is_op("+-"):
            sign = -1 if self.next().text == "-" else 1
        first = self.term()
        items = [(sign, first, (start, first.span[1]))]
        while self.is_op("+-"):
            s = -1 if self.next().text == "-" else 1
            t = self.term()
            items.append((s, t, (t.span[0], t.span[1])))
        if len(items) == 1 and sign == 1:
            return first
        node = RawSum(items)
        node.span = (start, items[-1][2][1])
        return node

    def term(self):
        first = self.power()
        num, den = [first], []
        seq = [("*", first)]            # порядок як у записі (потрібен для ЛР 6)
        last = first
        while self.is_op("*/"):
            op = self.next().text
            p = self.power()
            (num if op == "*" else den).append(p)
            seq.append((op, p))
            last = p
        if not den and len(num) == 1:
            return first
        node = RawProd(num, den)
        node.seq = seq
        node.span = (first.span[0], last.span[1])
        return node

    def power(self):
        base = self.atom()
        if self.is_op("^"):
            self.next()
            exp = self.power()
            node = Pow(base, exp)
            node.span = (base.span[0], exp.span[1])
            return node
        return base

    def atom(self):
        tok = self.next()
        if tok.kind == NUM:
            node = Const(parse_number(tok.text), tok.text)
            node.span = (tok.pos, tok.pos + len(tok.text))
            return node
        if tok.kind == ID:
            nxt = self.peek()
            if nxt is not None and nxt.kind == LP:
                self.next()
                args = []
                if self.peek() is not None and self.peek().kind == RP:
                    close = self.next()
                else:
                    while True:
                        args.append(self.expr())
                        if self.peek() is not None and self.peek().kind == COMMA:
                            self.next()
                            continue
                        close = self.expect(RP)
                        break
                node = Func(tok.text, args)
                node.span = (tok.pos, close.pos + 1)
                return node
            node = Var(tok.text)
            node.span = (tok.pos, tok.pos + len(tok.text))
            return node
        if tok.kind == LP:
            inner = self.expr()
            close = self.expect(RP)
            inner.span = (tok.pos, close.pos + 1)   # разом з дужками
            return inner
        raise ParseError(f"неочікувана лексема {tok.text!r}")


def parse(expr):
    return Parser(tokenize(expr)).parse()
