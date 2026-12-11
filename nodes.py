"""Вузли синтаксичного дерева (ЛР 2).

Є два види вузлів:
  * «сирі» RawSum / RawProd - те, що повертає парсер (a-b-c, a/b/c);
  * нормалізовані Sum / Prod - результат спрощення, де віднімання та
    ділення вже замінені додаванням від'ємних доданків і множенням
    на добуток знаменників.
"""
from dataclasses import dataclass, field
from fractions import Fraction


class Node:
    span = None   # (початок, кінець) у вхідному рядку


@dataclass(eq=False)
class Const(Node):
    value: Fraction
    text: str = ""


@dataclass(eq=False)
class Var(Node):
    name: str


@dataclass(eq=False)
class Func(Node):
    name: str
    args: list


@dataclass(eq=False)
class Pow(Node):
    base: Node
    exp: Node


@dataclass(eq=False)
class RawSum(Node):
    items: list          # [(знак +1/-1, вузол, (початок, кінець))]


@dataclass(eq=False)
class RawProd(Node):
    num: list            # множники чисельника
    den: list            # множники знаменника


@dataclass(eq=False)
class Sum(Node):
    const: Fraction      # сума всіх констант
    terms: list          # [(коефіцієнт, одночлен)]


@dataclass(eq=False)
class Prod(Node):
    coef: Fraction
    num: list
    den: list
