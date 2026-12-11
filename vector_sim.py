"""Імітаційна модель векторної ПКС із набором операційних пристроїв (ЛР 5).

Система: кілька пристроїв різних типів (суматори, блоки віднімання, блоки
множення-ділення). Кожен пристрій за раз виконує одну операцію, на яку
витрачає задану кількість тактів. Вхід - дерево паралельної форми з ЛР 2:
операція може стартувати, коли готові обидва її операнди і є вільний
пристрій потрібного типу.

Дві стратегії керування:
  * dynamic - операція стартує одразу, як тільки готова і є вільний пристрій
    (пріоритет - довший залишок шляху до кореня дерева);
  * tiers   - синхронно по ярусах: ярус k стартує, коли завершено весь ярус k-1.

Показники: T1 - час на одному пристрої (сума часів усіх операцій),
Tp - час на системі, S = T1/Tp - коефіцієнт прискорення,
E = S/N - ефективність (N - загальна кількість пристроїв).
"""
from dataclasses import dataclass, field
from fractions import Fraction

KIND_OF = {"+": "add", "-": "sub", "neg": "sub", "*": "muldiv", "/": "muldiv"}
KIND_NAME = {"add": "ADD", "sub": "SUB", "muldiv": "MD"}
KIND_TITLE = {"add": "суматор", "sub": "блок віднімання", "muldiv": "блок множення-ділення"}


class UnsupportedOp(Exception):
    def __init__(self, ops):
        self.ops = sorted(set(ops))
        super().__init__("Система не має пристроїв для операцій: " + ", ".join(self.ops))


@dataclass
class Config:
    n_add: int = 2
    n_sub: int = 1
    n_md: int = 2
    times: dict = field(default_factory=lambda: {
        "+": Fraction(1), "-": Fraction(1), "*": Fraction(2), "/": Fraction(4)})

    def counts(self):
        return {"add": self.n_add, "sub": self.n_sub, "muldiv": self.n_md}

    def n_units(self):
        return self.n_add + self.n_sub + self.n_md

    def time_of(self, op):
        return self.times["-" if op == "neg" else op]

    def describe(self):
        t = self.times
        return (f"{self.n_add} суматор(и) (+ = {_f(t['+'])}), "
                f"{self.n_sub} блок віднімання (- = {_f(t['-'])}), "
                f"{self.n_md} блок(и) множення-ділення (* = {_f(t['*'])}, / = {_f(t['/'])})")


def _f(v):
    v = Fraction(v)
    if v.denominator == 1:
        return str(v.numerator)
    return f"{float(v):g}"


@dataclass(eq=False)
class Task:
    order: int
    name: str
    text: str
    op: str
    kind: str
    time: Fraction
    tier: int
    deps: list = field(default_factory=list)
    rank: Fraction = Fraction(0)
    start: Fraction = None
    end: Fraction = None
    unit: object = None


@dataclass(eq=False)
class Unit:
    name: str
    kind: str
    free_at: Fraction = Fraction(0)
    busy: Fraction = Fraction(0)
    tasks: list = field(default_factory=list)


@dataclass
class Schedule:
    mode: str
    cfg: Config
    tasks: list
    units: list
    T1: Fraction
    Tp: Fraction
    Tinf: Fraction            # критичний шлях (необмежена кількість пристроїв)

    @property
    def speedup(self):
        return self.T1 / self.Tp

    @property
    def efficiency(self):
        return self.speedup / self.cfg.n_units()


def build_tasks(root, cfg, op_text):
    """Створює задачі за внутрішніми вузлами дерева (ЛР 2)."""
    tasks, bad = [], []

    def rec(n):
        if n.is_leaf:
            return None
        deps = [d for d in (rec(c) for c in n.children) if d is not None]
        if n.op not in KIND_OF:
            bad.append(n.op)
        t = Task(order=len(tasks), name=n.name, text=op_text(n), op=n.op,
                 kind=KIND_OF.get(n.op, "?"),
                 time=cfg.time_of(n.op) if n.op in KIND_OF else Fraction(0),
                 tier=n.level, deps=deps)
        tasks.append(t)
        return t

    top = rec(root)
    if bad:
        raise UnsupportedOp(bad)
    # rank: довжина шляху від задачі до кореня (включно)
    if top is not None:
        top.rank = top.time
        stack = [top]
        while stack:
            t = stack.pop()
            for d in t.deps:
                d.rank = d.time + t.rank
                stack.append(d)
    return tasks


def critical_path(tasks):
    memo = {}

    def f(t):
        if t not in memo:
            memo[t] = t.time + max((f(d) for d in t.deps), default=Fraction(0))
        return memo[t]
    return max((f(t) for t in tasks), default=Fraction(0))


def schedule(tasks, cfg, mode="dynamic"):
    for t in tasks:
        t.start = t.end = t.unit = None
    units = []
    for kind, n in cfg.counts().items():
        for i in range(1, n + 1):
            units.append(Unit(f"{KIND_NAME[kind]}{i}", kind))
    for t in tasks:
        if not any(u.kind == t.kind for u in units):
            raise UnsupportedOp([t.op])
    pending = list(tasks)
    time = Fraction(0)
    while pending:
        ready = []
        for t in pending:
            if any(d.end is None or d.end > time for d in t.deps):
                continue
            if mode == "tiers" and any(o.tier < t.tier and (o.end is None or o.end > time) for o in tasks):
                continue
            ready.append(t)
        ready.sort(key=lambda t: (-t.rank, t.tier, t.order))
        for t in ready:
            u = next((u for u in units if u.kind == t.kind and u.free_at <= time), None)
            if u is None:
                continue
            t.start, t.end, t.unit = time, time + t.time, u
            u.free_at = t.end
            u.busy += t.time
            u.tasks.append(t)
            pending.remove(t)
        if not pending:
            break
        time = min(t.end for t in tasks if t.end is not None and t.end > time)
    Tp = max((t.end for t in tasks), default=Fraction(0))
    T1 = sum((t.time for t in tasks), Fraction(0))
    return Schedule(mode, cfg, tasks, units, T1, Tp, critical_path(tasks))


def validate(s):
    """Перевірка коректності розкладу: залежності, перекриття, типи пристроїв."""
    for t in s.tasks:
        assert t.start is not None and t.unit is not None, f"{t.name} не заплановано"
        assert t.unit.kind == t.kind, f"{t.name}: неправильний тип пристрою"
        for d in t.deps:
            assert d.end <= t.start, f"{t.name} стартує раніше за {d.name}"
    for u in s.units:
        ts = sorted(u.tasks, key=lambda t: t.start)
        for a, b in zip(ts, ts[1:]):
            assert a.end <= b.start, f"перекриття на {u.name}: {a.name}/{b.name}"
    return True


def simulate(rep, cfg, op_text, mode="dynamic"):
    tasks = build_tasks(rep.root, cfg, op_text)
    return schedule(tasks, cfg, mode)


# ---------- текстова діаграма Ганта ----------
def gantt_text(s, width=5):
    if not all(t.start.denominator == 1 and t.end.denominator == 1 for t in s.tasks):
        return None
    total = int(s.Tp)
    lines = ["Такт    " + "".join(str(i).ljust(width) for i in range(total + 1))]
    for u in s.units:
        cells = [" " * width] * total
        row = [" "] * (total * width)
        for t in u.tasks:
            a, b = int(t.start), int(t.end)
            k = b - a
            box = "[" + t.name.center(width * k - 2) + "]"
            row[a * width:b * width] = list(box)
        lines.append(f"{u.name:<7} " + "".join(row))
    return "\n".join(lines)


# ---------- SVG діаграма Ганта ----------
def gantt_svg(s, title=""):
    scale = 46
    left, top, rowh = 80, 50, 44
    total = float(s.Tp)
    width = int(left + total * scale + 30)
    height = int(top + len(s.units) * rowh + 60)
    colors = {"add": ("#e8f3e8", "#3a9a3a"), "sub": ("#fde8e8", "#d04a4a"), "muldiv": ("#e8eefc", "#4a6fd8")}
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'viewBox="0 0 {width} {height}" font-family="Arial, sans-serif" font-size="13">',
           '<rect width="100%" height="100%" fill="white"/>']
    if title:
        out.append(f'<text x="10" y="22" font-size="14" fill="#333">{_esc(title)}</text>')
    step = 1 if total <= 30 else 2
    k = 0
    while k <= total + 1e-9:
        x = left + k * scale
        out.append(f'<line x1="{x}" y1="{top-8}" x2="{x}" y2="{top+len(s.units)*rowh}" stroke="#e5e5e5"/>')
        out.append(f'<text x="{x}" y="{top-14}" text-anchor="middle" fill="#666">{k:g}</text>')
        k += step
    for i, u in enumerate(s.units):
        y = top + i * rowh
        out.append(f'<text x="8" y="{y+rowh/2+4}" font-weight="bold">{u.name}</text>')
        for t in u.tasks:
            x1 = left + float(t.start) * scale
            w = float(t.time) * scale
            fill, stroke = colors[t.kind]
            out.append(f'<rect x="{x1:.1f}" y="{y+6}" width="{w-2:.1f}" height="{rowh-14}" rx="5" fill="{fill}" stroke="{stroke}">'
                       f'<title>{_esc(t.name + " = " + t.text)}  [{float(t.start):g}; {float(t.end):g}]</title></rect>')
            out.append(f'<text x="{x1+(w-2)/2:.1f}" y="{y+rowh/2+4}" text-anchor="middle">{t.name}</text>')
    ytxt = top + len(s.units) * rowh + 28
    out.append(f'<text x="{left}" y="{ytxt}" fill="#333">T1 = {_f(s.T1)},  Tp = {_f(s.Tp)},  '
               f'S = {float(s.speedup):.2f},  E = {float(s.efficiency):.2f}</text>')
    out.append("</svg>")
    return "\n".join(out)


def _esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
