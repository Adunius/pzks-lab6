"""Повний ланцюжок ЛР 2: перевірка (ЛР 1) -> розбір -> спрощення -> дерево."""
from dataclasses import dataclass, field
from analyzer import analyze
from exprparser import parse
from nodes import Const, RawSum
from simplify import simplify, unparse, fmt_num
from ptree import build, tiers, stats, tree_to_str


@dataclass
class Report:
    expr: str
    lab1_issues: list = field(default_factory=list)   # помилки ЛР 1
    zero_div: list = field(default_factory=list)      # [(номер доданка, текст доданка, текст знаменника, опис)]
    simplified: str = ""
    value: object = None                              # Fraction, якщо вираз - константа
    root: object = None                               # корінь дерева (TNode)
    tier_list: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    tree_text: str = ""

    @property
    def ok(self):
        return not self.lab1_issues and not self.zero_div


def process(expr: str) -> Report:
    rep = Report(expr)
    res = analyze(expr)
    if not res.ok:
        rep.lab1_issues = res.issues
        rep._lab1 = res
        return rep

    raw = parse(expr)
    node, errors = simplify(raw)

    if errors:
        # шукаємо, у якому доданку верхнього рівня виникла помилка
        if isinstance(raw, RawSum):
            terms = [(i + 1, span) for i, (_s, _n, span) in enumerate(raw.items)]
        else:
            terms = [(1, raw.span)]
        for e in errors:
            idx, tspan = next(((i, sp) for i, sp in terms
                               if sp[0] <= e.span[0] and e.span[1] <= sp[1]), (1, (0, len(expr))))
            rep.zero_div.append((idx, expr[tspan[0]:tspan[1]].strip(),
                                 expr[e.span[0]:e.span[1]], e.what))
        return rep

    rep.simplified = unparse(node)
    if isinstance(node, Const):
        rep.value = node.value
    root = build(node)
    rep.root = root
    rep.tier_list = tiers(root)
    rep.stats = stats(root, rep.tier_list)
    rep.tree_text = tree_to_str(root)
    return rep
