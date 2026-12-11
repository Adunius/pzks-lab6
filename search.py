"""Вибір оптимальної форми та направлений пошук (ЛР 6).

Критерій оптимальності: мінімальний час виконання Tp на заданій системі
(за рівності - менший T1, потім менша кількість операцій).

Направлений пошук: починаємо з найкращої з типових форм і по черзі для
кожної суми/добутку пробуємо інші політики об'єднання (типові та випадкові),
кожного разу моделюючи виконання на системі; зміна приймається, лише якщо
час зменшився. Так форма «підлаштовується» під архітектуру системи.
"""
import random
from dataclasses import dataclass, field
from fractions import Fraction
from analyzer import analyze
from exprparser import parse
from simplify import simplify, unparse
from pipeline import process
from ptree import tiers, tree_to_str, op_text
from vector_sim import Config, build_tasks, schedule, validate, UnsupportedOp
from forms import build_form, build_raw, count_nodes, BASE_POLICIES

NAMES = {
    "raw": "Як записано (без перетворень)",
    "chain": "Послідовна після спрощення",
    "level": "Мінімальна висота (ЛР 2)",
    "time": "За часом готовності",
    "sep": "Розділені групи (+/− та ×/÷)",
    "search": "Знайдена направленим пошуком",
}


@dataclass
class Form:
    key: str
    name: str
    root: object
    sched: object
    plan: list = None

    @property
    def Tp(self): return self.sched.Tp
    @property
    def T1(self): return self.sched.T1
    @property
    def ops(self): return len(self.sched.tasks)
    @property
    def height(self): return max((t.tier for t in self.sched.tasks), default=0)
    @property
    def S(self): return self.sched.speedup
    @property
    def E(self): return self.sched.efficiency

    def rank(self):
        return (self.Tp, self.T1, self.ops)


def evaluate(root, cfg, mode="dynamic"):
    tiers(root)
    tasks = build_tasks(root, cfg, op_text)
    return schedule(tasks, cfg, mode)


@dataclass
class Exploration:
    expr: str
    simplified: str
    cfg: object
    mode: str
    forms: list                 # усі форми (включно з знайденою)
    trace: list                 # хід направленого пошуку
    random_stats: dict
    nodes: list = field(default_factory=list)     # опис сум/добутків (для ходу пошуку)
    best: object = None
    baseline: object = None     # форма «як записано»


def prepare(expr):
    """Перевірка (ЛР 1 + ділення на нуль) і розбір. Повертає (rep, raw, node)."""
    rep = process(expr)
    if not rep.ok:
        return rep, None, None
    raw = parse(expr)
    node, _ = simplify(raw)
    return rep, raw, node


def explore(expr, cfg, mode="dynamic", rounds=4, randoms=10, samples=200):
    rep, raw, node = prepare(expr)
    if not rep.ok:
        return rep, None
    if rep.value is not None or not rep.tier_list:
        return rep, None
    n = count_nodes(node, cfg)
    forms = []

    # 1) форма «як записано»
    root0 = build_raw(raw)
    forms.append(Form("raw", NAMES["raw"], root0, evaluate(root0, cfg, mode)))

    # 2) типові форми (однакова політика для всіх сум і добутків)
    uniform = {}
    for pol in ["chain", "level", "time", "sep"]:
        plan = [pol] * n
        root, _ = build_form(node, plan, cfg)
        f = Form(pol, NAMES[pol], root, evaluate(root, cfg, mode), plan)
        forms.append(f)
        uniform[pol] = f

    # 3) направлений пошук
    start = uniform["level"]            # стартуємо з дерева мінімальної висоти (ЛР 2)
    plan = list(start.plan)
    best = start.rank()
    trace = [(0, "-", f"початок: «{NAMES[start.key]}»", start.Tp, start.T1)]
    candidates = BASE_POLICIES + [f"rand{k}" for k in range(randoms)]
    for rnd in range(1, rounds + 1):
        improved = False
        for k in range(n):
            for pol in candidates:
                if pol == plan[k]:
                    continue
                trial = plan[:k] + [pol] + plan[k + 1:]
                root, _ = build_form(node, trial, cfg)
                s = evaluate(root, cfg, mode)
                r = (s.Tp, s.T1, len(s.tasks))
                if r < best:
                    plan, best = trial, r
                    improved = True
                    trace.append((rnd, k + 1, pol, s.Tp, s.T1))
        if not improved:
            break
    root, _ = build_form(node, plan, cfg)
    found = Form("search", NAMES["search"], root, evaluate(root, cfg, mode), plan)
    validate(found.sched)
    forms.append(found)

    # 4) дослідження: випадкові форми
    rng = random.Random(2024)
    tps = []
    for _ in range(samples):
        rp = [f"rand{rng.randrange(10 ** 6)}" for _ in range(n)]
        r, _ = build_form(node, rp, cfg)
        tps.append(evaluate(r, cfg, mode).Tp)
    stats = {
        "n": samples,
        "min": min(tps), "max": max(tps),
        "mean": sum(tps, Fraction(0)) / len(tps),
        "worse": sum(1 for t in tps if t > found.Tp),
        "equal": sum(1 for t in tps if t == found.Tp),
        "better": sum(1 for t in tps if t < found.Tp),
    }
    for f in forms:
        validate(f.sched)
    # при рівності показників віддаємо перевагу типовій формі (знайдена пошуком
    # вважається оптимальною лише якщо вона строго краща)
    best_form = min(forms, key=lambda f: (f.rank(), 1 if f.key == "search" else 0))
    descr = []
    build_form(node, [], cfg, collect=descr)
    ex = Exploration(expr, unparse(node), cfg, mode, forms, trace, stats, descr, best_form, forms[0])
    return rep, ex


def architecture_study(expr, configs, times, mode="dynamic"):
    """Оптимальна форма для різних конфігурацій системи (адекватність архітектурі)."""
    rows = []
    for a, sb, m in configs:
        cfg = Config(a, sb, m, dict(times))
        _, ex = explore(expr, cfg, mode, rounds=3, randoms=6, samples=1)
        if ex is None:
            return None
        level = next(f for f in ex.forms if f.key == "level")
        rows.append({"cfg": cfg, "best": ex.best, "level": level, "raw": ex.baseline})
    return rows
