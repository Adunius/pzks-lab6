"""Дерево паралельної форми мінімальної висоти та максимальної ширини (ЛР 2).

Ідея алгоритму. Кожна сума (a+b-c...) і кожен добуток (a*b/c...) - це
набір «елементів» із різною готовністю (ярусом, на якому значення
з'являється; для змінних і констант - 0). Щоб висота була мінімальною,
двічі поспіль беремо два найменш «пізніх» елементи й об'єднуємо їх однією
операцією (ярус нового вузла = max(ярусів) + 1). Це «жадібне» об'єднання
(як у коді Гафмана) дає мінімально можливу висоту, а за рівної готовності
всі пари об'єднуються одночасно, тобто ярус заповнюється максимально.
Знаки враховуються так: «+»+«+» -> «+»; «-»+«-» -> «+» (результат - від'ємний
елемент); «+»+«-» -> «-». Тому віднімання та ділення теж розпаралелюються
без додаткових операцій.
"""
import heapq
from dataclasses import dataclass, field
from fractions import Fraction
from nodes import Const, Var, Func, Pow, Sum, Prod
from simplify import fmt_num, is_nice, mul_const


@dataclass(eq=False)
class TNode:
    op: str                 # None для листка; '+','-','*','/','^','neg' або ім'я функції
    label: str
    children: list
    level: int
    x: float = 0.0
    name: str = ""          # t1, t2, ... для операцій

    @property
    def is_leaf(self):
        return self.op is None


def leaf(label):
    return TNode(None, label, [], 0)


def op(symbol, children, label=None):
    return TNode(symbol, label or symbol, children, max(c.level for c in children) + 1)


def combine(items, plus, minus):
    """Об'єднує елементи [(додатний?, вузол)] у дерево мінімальної висоти."""
    heap = [(n.level, i, pos, n) for i, (pos, n) in enumerate(items)]
    heapq.heapify(heap)
    counter = len(items)
    while len(heap) > 1:
        _, _, p1, a = heapq.heappop(heap)
        _, _, p2, b = heapq.heappop(heap)
        if p1 == p2:
            node, pos = op(plus, [a, b]), p1
        else:
            first, second = (a, b) if p1 else (b, a)
            node, pos = op(minus, [first, second]), True
        heapq.heappush(heap, (node.level, counter, pos, node))
        counter += 1
    _, _, pos, node = heap[0]
    return pos, node


def build(n):
    if isinstance(n, Const):
        return leaf(fmt_num(n.value))
    if isinstance(n, Var):
        return leaf(n.name)
    if isinstance(n, Func):
        if not n.args:
            return leaf(n.name + "()")
        return op(n.name, [build(a) for a in n.args])
    if isinstance(n, Pow):
        return op("^", [build(n.base), build(n.exp)])
    if isinstance(n, Sum):
        items = [(c > 0, build(mul_const(abs(c), m))) for c, m in n.terms]
        if n.const != 0:
            items.append((n.const > 0, leaf(fmt_num(abs(n.const)))))
        pos, node = combine(items, "+", "-")
        return node if pos else op("neg", [node], "-")
    if isinstance(n, Prod):
        mag = abs(n.coef)
        nums = [build(f) for f in n.num]
        dens = [build(f) for f in n.den]
        if mag != 1:
            if is_nice(mag):
                nums.insert(0, leaf(fmt_num(mag)))
            else:
                if mag.numerator != 1:
                    nums.insert(0, leaf(str(mag.numerator)))
                dens.insert(0, leaf(str(mag.denominator)))
        if not nums:
            nums = [leaf("1")]
        _, node = combine([(True, x) for x in nums] + [(False, x) for x in dens], "*", "/")
        return op("neg", [node], "-") if n.coef < 0 else node
    raise TypeError(n)


# ---------- розкладка, яруси, статистика ----------
def assign_x(root):
    """Координата x: листки - по порядку обходу, операція - середнє дітей."""
    counter = [0]

    def rec(n):
        if n.is_leaf:
            n.x = float(counter[0])
            counter[0] += 1
        else:
            for c in n.children:
                rec(c)
            n.x = sum(c.x for c in n.children) / len(n.children)
    rec(root)


def tiers(root):
    """Список ярусів: tiers[k-1] - операції ярусу k (зліва направо)."""
    assign_x(root)
    ops = []

    def collect(n):
        if not n.is_leaf:
            ops.append(n)
            for c in n.children:
                collect(c)
    collect(root)
    height = root.level
    result = [[] for _ in range(height)]
    for n in ops:
        result[n.level - 1].append(n)
    counter = 1
    for tier in result:
        tier.sort(key=lambda n: n.x)
        for n in tier:
            n.name = f"t{counter}"
            counter += 1
    return result


def operand_text(n):
    return n.label if n.is_leaf else n.name


def op_text(n):
    args = [operand_text(c) for c in n.children]
    if n.op == "neg":
        return "-" + args[0]
    if n.op in "+-*/^" and len(args) == 2:
        return f"{args[0]} {n.op} {args[1]}"
    return f"{n.op}({', '.join(args)})"


def tree_to_str(n):
    if n.is_leaf:
        return n.label
    if n.op == "neg":
        return "-" + tree_to_str(n.children[0])
    if n.op in "+-*/^" and len(n.children) == 2:
        return f"({tree_to_str(n.children[0])} {n.op} {tree_to_str(n.children[1])})"
    return f"{n.op}({', '.join(tree_to_str(c) for c in n.children)})"


def stats(root, tier_list):
    ops = sum(len(t) for t in tier_list)
    height = len(tier_list)
    width = max((len(t) for t in tier_list), default=0)
    return {"height": height, "width": width, "ops": ops,
            "speedup": (ops / height) if height else 1.0}


# ---------- SVG ----------
def to_svg(root, tier_list, title=""):
    leaves = []

    def lv(n):
        if n.is_leaf:
            leaves.append(n)
        for c in n.children:
            lv(c)
    lv(root)
    dx, dy, left, top = 64, 76, 90, 50
    h = len(tier_list)
    width = left + max(len(leaves), 1) * dx + 20
    height = top + (h + 1) * dy + 30

    def px(n):
        return left + n.x * dx + dx / 2

    def py(n):
        return top + n.level * dy

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'viewBox="0 0 {width} {height}" font-family="Arial, sans-serif" font-size="15">',
           f'<rect width="100%" height="100%" fill="white"/>']
    if title:
        out.append(f'<text x="10" y="22" font-size="14" fill="#333">{_esc(title)}</text>')
    for k in range(0, h + 1):
        y = py(type("T", (), {"level": k})())
        name = "операнди" if k == 0 else f"ярус {k}"
        out.append(f'<line x1="{left-10}" y1="{y}" x2="{width-10}" y2="{y}" stroke="#e5e5e5" stroke-dasharray="4 4"/>')
        out.append(f'<text x="8" y="{y+5}" fill="#666" font-size="13">{name}</text>')

    def edges(n):
        for c in n.children:
            out.append(f'<line x1="{px(n):.1f}" y1="{py(n):.1f}" x2="{px(c):.1f}" y2="{py(c):.1f}" stroke="#555"/>')
            edges(c)
    edges(root)

    def nodes(n):
        if n.is_leaf:
            w = max(26, 9 * len(n.label) + 12)
            out.append(f'<rect x="{px(n)-w/2:.1f}" y="{py(n)-13:.1f}" width="{w}" height="26" rx="6" '
                       f'fill="#eef3ff" stroke="#4a6fd8"/>')
            out.append(f'<text x="{px(n):.1f}" y="{py(n)+5:.1f}" text-anchor="middle">{_esc(n.label)}</text>')
        else:
            out.append(f'<circle cx="{px(n):.1f}" cy="{py(n):.1f}" r="16" fill="#fff4e0" stroke="#d98a00"/>')
            sym = n.label if len(n.label) <= 3 else n.label[:3]
            out.append(f'<text x="{px(n):.1f}" y="{py(n)+5:.1f}" text-anchor="middle" font-weight="bold">{_esc(sym)}</text>')
        for c in n.children:
            nodes(c)
    nodes(root)
    out.append("</svg>")
    return "\n".join(out)


def _esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
