"""Побудова еквівалентних дерев (графів паралельної форми) виразу (ЛР 6).

Усі форми математично еквівалентні, але відрізняються тим, як саме
об'єднуються операнди кожної суми та кожного добутку. Форма задається
«планом»: для кожної суми/добутку вказано політику об'єднання:

  level  - за ярусами (дерево мінімальної висоти, ЛР 2);
  time   - за очікуваним часом готовності з урахуванням часу операцій;
  sep    - спочатку окремо додатні та від'ємні операнди (чисельник і
           знаменник), потім одна операція «-» або «/» (мінімум дорогих ділень);
  chain  - послідовно зліва направо;
  randK  - випадкове об'єднання (K - число для генератора, форма відтворювана).
"""
import random
from fractions import Fraction
from nodes import Const, Var, Func, Pow, Sum, Prod, RawSum, RawProd
from ptree import TNode, leaf, op as _op, combine as level_combine
from simplify import fmt_num, is_nice, mul_const, unparse

BASE_POLICIES = ["level", "time", "sep", "chain"]


# ---------- допоміжні ----------
def tcost(cfg, symbol):
    """Час операції (для ^ та функцій система не має пристроїв - 0)."""
    if symbol == "neg":
        return cfg.times["-"]
    return cfg.times.get(symbol, Fraction(0))


def ready_of(n, cfg):
    """Очікуваний час готовності вузла (без урахування обмеження на пристрої)."""
    if n.is_leaf:
        return Fraction(0)
    return max(ready_of(c, cfg) for c in n.children) + tcost(cfg, n.op)


def mk(symbol, children, label=None):
    return _op(symbol, children, label)


def merge(a, pa, b, pb, plus, minus):
    """Об'єднання двох елементів зі знаками (додатний/від'ємний)."""
    if pa == pb:
        return mk(plus, [a, b]), pa
    first, second = (a, b) if pa else (b, a)
    return mk(minus, [first, second]), True


# ---------- політики об'єднання: items = [(додатний?, вузол)] ----------
def pol_level(items, plus, minus, cfg, rng):
    return level_combine(items, plus, minus)


def pol_time(items, plus, minus, cfg, rng):
    pool = list(items)
    while len(pool) > 1:
        pool.sort(key=lambda it: ready_of(it[1], cfg))    # стабільне сортування
        (pa, a), (pb, b) = pool[0], pool[1]
        del pool[:2]
        node, pos = merge(a, pa, b, pb, plus, minus)
        pool.append((pos, node))
    return pool[0]


def _group_tree(nodes, plus, cfg):
    pool = list(nodes)
    while len(pool) > 1:
        pool.sort(key=lambda n: ready_of(n, cfg))
        a, b = pool[0], pool[1]
        del pool[:2]
        pool.append(mk(plus, [a, b]))
    return pool[0]


def pol_sep(items, plus, minus, cfg, rng):
    P = [n for pos, n in items if pos]
    N = [n for pos, n in items if not pos]
    if not N:
        return True, _group_tree(P, plus, cfg)
    if not P:
        return False, _group_tree(N, plus, cfg)
    return True, mk(minus, [_group_tree(P, plus, cfg), _group_tree(N, plus, cfg)])


def pol_chain(items, plus, minus, cfg, rng):
    seed = next((i for i, (p, _) in enumerate(items) if p), None)
    if seed is None:                       # усі від'ємні: ланцюжок сум з прапорцем «−»
        acc = items[0][1]
        for _, n in items[1:]:
            acc = mk(plus, [acc, n])
        return False, acc
    acc = items[seed][1]
    for i, (p, n) in enumerate(items):
        if i != seed:
            acc = mk(plus if p else minus, [acc, n])
    return True, acc


def pol_rand(items, plus, minus, cfg, rng):
    pool = list(items)
    while len(pool) > 1:
        i, j = rng.sample(range(len(pool)), 2)
        (pa, a), (pb, b) = pool[i], pool[j]
        for k in sorted((i, j), reverse=True):
            del pool[k]
        node, pos = merge(a, pa, b, pb, plus, minus)
        pool.append((pos, node))
    return pool[0]


POLICY_FUNCS = {"level": pol_level, "time": pol_time, "sep": pol_sep, "chain": pol_chain}


def apply_policy(policy, items, plus, minus, cfg, node_index):
    if policy.startswith("rand"):
        rng = random.Random(int(policy[4:]) * 7919 + node_index * 104729)
        return pol_rand(items, plus, minus, cfg, rng)
    return POLICY_FUNCS[policy](items, plus, minus, cfg, None)


# ---------- побудова дерева за планом ----------
def build_form(root, plan, cfg, collect=None):
    """plan - список політик за порядком обходу сум і добутків (у глибину)."""
    counter = [0]

    def rec(n):
        if isinstance(n, Const):
            return leaf(fmt_num(n.value))
        if isinstance(n, Var):
            return leaf(n.name)
        if isinstance(n, Func):
            return leaf(n.name + "()") if not n.args else mk(n.name, [rec(a) for a in n.args])
        if isinstance(n, Pow):
            return mk("^", [rec(n.base), rec(n.exp)])
        k = counter[0]
        counter[0] += 1
        if collect is not None:
            collect.append(("сума" if isinstance(n, Sum) else "добуток", unparse(n)))
        policy = plan[k] if k < len(plan) else "time"
        if isinstance(n, Sum):
            items = [(c > 0, rec(mul_const(abs(c), m))) for c, m in n.terms]
            if n.const != 0:
                items.append((n.const > 0, leaf(fmt_num(abs(n.const)))))
            pos, node = apply_policy(policy, items, "+", "-", cfg, k)
            return node if pos else mk("neg", [node], "-")
        if isinstance(n, Prod):
            mag = abs(n.coef)
            nums = [rec(f) for f in n.num]
            dens = [rec(f) for f in n.den]
            if mag != 1:
                if is_nice(mag):
                    nums.insert(0, leaf(fmt_num(mag)))
                else:
                    if mag.numerator != 1:
                        nums.insert(0, leaf(str(mag.numerator)))
                    dens.insert(0, leaf(str(mag.denominator)))
            if not nums:
                nums = [leaf("1")]
            _, node = apply_policy(policy, [(True, x) for x in nums] + [(False, x) for x in dens],
                                   "*", "/", cfg, k)
            return mk("neg", [node], "-") if n.coef < 0 else node
        raise TypeError(n)

    tree = rec(root)
    return tree, counter[0]


def count_nodes(root, cfg):
    return build_form(root, [], cfg)[1]


# ---------- форма «як записано» (без жодних перетворень) ----------
def build_raw(raw):
    def rec(n):
        if isinstance(n, Const):
            return leaf(fmt_num(n.value))
        if isinstance(n, Var):
            return leaf(n.name)
        if isinstance(n, Func):
            return leaf(n.name + "()") if not n.args else mk(n.name, [rec(a) for a in n.args])
        if isinstance(n, Pow):
            return mk("^", [rec(n.base), rec(n.exp)])
        if isinstance(n, RawSum):
            (s0, c0, _), rest = n.items[0], n.items[1:]
            acc = rec(c0)
            if s0 < 0:
                acc = mk("neg", [acc], "-")
            for s, c, _sp in rest:
                acc = mk("+" if s > 0 else "-", [acc, rec(c)])
            return acc
        if isinstance(n, RawProd):
            (_, c0), rest = n.seq[0], n.seq[1:]
            acc = rec(c0)
            for o, c in rest:
                acc = mk(o, [acc, rec(c)])
            return acc
        raise TypeError(n)
    return rec(raw)
