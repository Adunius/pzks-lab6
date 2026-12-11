"""Нормалізація та оптимізація виразу (ЛР 2).

Що робить:
  1. віднімання -> додавання від'ємних доданків, ділення -> множення на
     добуток знаменників (a-b-c -> a-(b+c), a/b/c -> a/(b*c));
  2. розкриття дужок перед + та - (вкладені суми «розгортаються»),
     розкриття вкладених добутків (a/(b/c) -> a*c/b);
  3. згортання констант (точна арифметика: Fraction);
  4. спрощення 0 та 1 (x+0, 1*x, 0*x);
  5. групування однакових доданків (a+a -> 2*a, x-x -> 0, a*b+2*b*a -> 3*a*b);
  6. виявлення ділення на нуль (з позицією знаменника у вхідному рядку).
"""
from dataclasses import dataclass
from fractions import Fraction
from nodes import (Const, Var, Func, Pow, RawSum, RawProd, Sum, Prod)


@dataclass
class ZeroDiv:
    span: tuple       # позиція знаменника (або степеня) у вхідному рядку
    what: str         # короткий опис


# ---------- форматування чисел ----------
def is_nice(v: Fraction) -> bool:
    """Чи має число скінченний десятковий запис (знаменник лише з 2 і 5)."""
    d = v.denominator
    for p in (2, 5):
        while d % p == 0:
            d //= p
    return d == 1


def fmt_num(v: Fraction) -> str:
    if v.denominator == 1:
        return str(v.numerator)
    if not is_nice(v):
        return f"{v.numerator}/{v.denominator}"
    k = 0
    while (v * 10 ** k).denominator != 1:
        k += 1
    scaled = int(abs(v) * 10 ** k)
    s = str(scaled).rjust(k + 1, "0")
    s = s[:-k] + "." + s[-k:]
    return ("-" if v < 0 else "") + s


# ---------- конструктори ----------
def make_prod(coef, num, den):
    if coef == 0:
        return Const(Fraction(0))
    if not num and not den:
        return Const(coef)
    if coef == 1 and len(num) == 1 and not den:
        return num[0]
    return Prod(coef, list(num), list(den))


def mul_const(c, mono):
    """c * mono, де mono - вузол з коефіцієнтом 1."""
    if isinstance(mono, Prod):
        return make_prod(c * mono.coef, mono.num, mono.den)
    return make_prod(c, [mono], [])


def make_sum(const, terms):
    terms = [(c, m) for c, m in terms if c != 0]
    if not terms:
        return Const(const)
    if const == 0 and len(terms) == 1:
        c, m = terms[0]
        return mul_const(c, m)
    return Sum(const, terms)


def as_term(n):
    """Розкладає вузол на (коефіцієнт, одночлен); для константи одночлен None."""
    if isinstance(n, Const):
        return n.value, None
    if isinstance(n, Prod):
        return n.coef, make_prod(Fraction(1), n.num, n.den)
    return Fraction(1), n


# ---------- канонічний ключ (для групування однакових доданків) ----------
def key(n):
    if isinstance(n, Const):
        return "#" + str(n.value)
    if isinstance(n, Var):
        return n.name
    if isinstance(n, Func):
        return n.name + "(" + ",".join(key(a) for a in n.args) + ")"
    if isinstance(n, Pow):
        return "(" + key(n.base) + ")^(" + key(n.exp) + ")"
    if isinstance(n, Prod):
        return ("P[%s|%s|%s]" % (n.coef, ",".join(sorted(key(x) for x in n.num)),
                                 ",".join(sorted(key(x) for x in n.den))))
    if isinstance(n, Sum):
        return "S[%s;%s]" % (n.const, ",".join(sorted("%s*%s" % (c, key(m)) for c, m in n.terms)))
    raise TypeError(n)


# ---------- запис нормалізованого виразу ----------
def unparse(n, ctx=0):
    """ctx: 0 - верхній рівень, 1 - доданок, 2 - множник, 3 - операнд ^ або знаменник."""
    if isinstance(n, Const):
        s = fmt_num(n.value)
        return f"({s})" if (n.value < 0 and ctx >= 2) else s
    if isinstance(n, Var):
        return n.name
    if isinstance(n, Func):
        return n.name + "(" + ", ".join(unparse(a) for a in n.args) + ")"
    if isinstance(n, Pow):
        return unparse(n.base, 3) + "^" + unparse(n.exp, 3)
    if isinstance(n, Sum):
        parts = [(c < 0, unparse(mul_const(abs(c), m), 1)) for c, m in n.terms]
        if n.const != 0:
            parts.append((n.const < 0, fmt_num(abs(n.const))))
        s = ("-" if parts[0][0] else "") + parts[0][1]
        for neg, txt in parts[1:]:
            s += (" - " if neg else " + ") + txt
        return f"({s})" if ctx >= 2 else s
    if isinstance(n, Prod):
        mag = abs(n.coef)
        nums = []
        dens = []
        if mag != 1:
            if is_nice(mag):
                nums.append(fmt_num(mag))
            else:
                if mag.numerator != 1:
                    nums.append(str(mag.numerator))
                dens.append(str(mag.denominator))
        nums += [unparse(f, 2) for f in n.num]
        dens += [unparse(f, 3) for f in n.den]
        s = "*".join(nums) if nums else "1"
        if dens:
            s += "/" + (dens[0] if len(dens) == 1 else "(" + "*".join(dens) + ")")
        if n.coef < 0:
            s = "-" + s
        return f"({s})" if ctx >= 2 else s
    raise TypeError(n)


# ---------- спрощувач ----------
class Simplifier:
    def __init__(self):
        self.errors = []

    def run(self, n):
        if isinstance(n, (Const, Var)):
            return n
        if isinstance(n, Func):
            return Func(n.name, [self.run(a) for a in n.args])
        if isinstance(n, Pow):
            return self.power(self.run(n.base), self.run(n.exp), n)
        if isinstance(n, RawSum):
            return self.sum(n)
        if isinstance(n, RawProd):
            return self.prod(n)
        raise TypeError(n)

    def power(self, b, e, raw):
        if isinstance(b, Const) and isinstance(e, Const) \
                and e.value.denominator == 1 and abs(e.value) <= 64:
            ex = int(e.value)
            if b.value == 0 and ex < 0:
                self.errors.append(ZeroDiv(raw.span, "нуль у від'ємному степені"))
                return Const(Fraction(1))
            return Const(b.value ** ex)
        if isinstance(e, Const) and e.value == 1:
            return b
        if isinstance(e, Const) and e.value == 0:
            return Const(Fraction(1))
        return Pow(b, e)

    def sum(self, n):
        const = Fraction(0)
        acc = {}

        def add(s, c, mono):
            nonlocal const
            if mono is None:
                const += s * c
                return
            k = key(mono)
            if k in acc:
                acc[k][0] += s * c
            else:
                acc[k] = [s * c, mono]

        for s, child, _span in n.items:
            x = self.run(child)
            if isinstance(x, Sum):          # розкриття дужок
                const += s * x.const
                for c, m in x.terms:
                    add(s, c, m)
            else:
                c, m = as_term(x)
                add(s, c, m)
        return make_sum(const, [(c, m) for c, m in acc.values()])

    def prod(self, n):
        coef = Fraction(1)
        num, den = [], []

        def put(x, mult, raw):
            nonlocal coef, num, den
            if isinstance(x, Const):
                if mult == 1:
                    coef *= x.value
                elif x.value == 0:
                    self.errors.append(ZeroDiv(raw.span, "знаменник дорівнює 0"))
                else:
                    coef /= x.value
            elif isinstance(x, Prod):       # розкриття вкладених добутків
                if mult == 1:
                    coef *= x.coef
                    num += x.num
                    den += x.den
                else:
                    coef /= x.coef
                    num += x.den
                    den += x.num
            else:
                (num if mult == 1 else den).append(x)

        for f in n.num:
            put(self.run(f), 1, f)
        for f in n.den:
            put(self.run(f), -1, f)
        return make_prod(coef, num, den)


def simplify(raw):
    """Повертає (нормалізований вузол, список помилок ділення на нуль)."""
    s = Simplifier()
    res = s.run(raw)
    return res, s.errors
