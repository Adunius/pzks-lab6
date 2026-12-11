"""Автотести ЛР 6. Запуск: python test_lab6.py"""
import random
from fractions import Fraction
from search import explore, architecture_study, prepare
from forms import build_form, build_raw, count_nodes, BASE_POLICIES
from vector_sim import Config, UnsupportedOp

EXPRS = [
    "a/b/c/d/e/f/g/h",
    "a-b-c-d-e-f-g-h",
    "a*(b-4) - 2*b*c - c*d - a*c*d/e/f/g - g-h-i-j",
    "(A+B)+C/D+G+(K/L+M+N)",
    "a+b*c + k - x",
    "a*b*c*d/e/f + g*h*i - j/k/l - m*n*o*p",
    "a/b/c + d/e/f + g/h/i + j*k*l*m*n",
    "-a-b-c",
    "a-((b-c-d)-(e-f)-g)-h",
]


def eval_tree(n, env):
    if n.is_leaf:
        if n.label in env:
            return env[n.label]
        return Fraction(n.label)
    v = [eval_tree(c, env) for c in n.children]
    if n.op == "+": return v[0] + v[1]
    if n.op == "-": return v[0] - v[1]
    if n.op == "*": return v[0] * v[1]
    if n.op == "/": return v[0] / v[1]
    if n.op == "neg": return -v[0]
    raise ValueError(n.op)


def reference(expr, env):
    return eval(expr, {"__builtins__": {}}, dict(env))


def make_env(expr, rng):
    names = sorted({t for t in __import__("re").findall(r"[A-Za-z_]\w*", expr)})
    return {nm: Fraction(rng.randint(2, 9), rng.randint(1, 5)) for nm in names}


def run():
    failed = total = 0

    def check(name, ok, detail=""):
        nonlocal failed, total
        total += 1
        print(("OK   " if ok else "FAIL ") + name)
        if not ok:
            failed += 1
            print("     " + detail)

    cfg = Config()
    rng = random.Random(7)

    # 1) усі форми еквівалентні вихідному виразу (числова перевірка)
    for e in EXPRS:
        rep, raw, node = prepare(e)
        n = count_nodes(node, cfg)
        plans = [[p] * n for p in BASE_POLICIES]
        plans += [[f"rand{rng.randrange(10**6)}" for _ in range(n)] for _ in range(25)]
        ok = True
        for env_i in range(3):
            env = make_env(e, rng)
            ref = reference(e, env)
            if eval_tree(build_raw(raw), env) != ref:
                ok = False
            for plan in plans:
                tree, _ = build_form(node, plan, cfg)
                if eval_tree(tree, env) != ref:
                    ok = False
        check(f"еквівалентність форм: {e}", ok)

    # 2) інваріанти пошуку
    for e in EXPRS:
        rep, ex = explore(e, cfg, samples=20)
        named = [f for f in ex.forms if f.key != "search"]
        found = ex.forms[-1]
        lvl = next(f for f in ex.forms if f.key == "level")
        tps = [t[3] for t in ex.trace]
        ok = (all(ex.best.Tp <= f.Tp for f in ex.forms)
              and found.Tp <= lvl.Tp
              and all(a >= b for a, b in zip(tps, tps[1:])))
        check(f"інваріанти пошуку: {e}", ok, f"best={ex.best.Tp}, trace={tps}")

    # 3) відомі результати (2 суматори, 1 віднімання, 2 множення-ділення; 1/1/2/4)
    expected = {
        "a/b/c/d/e/f/g/h": {"raw": 28, "level": 12, "sep": 12},
        "a*(b-4) - 2*b*c - c*d - a*c*d/e/f/g - g-h-i-j": {"raw": 21, "level": 14, "time": 13, "sep": 12, "search": 12},
        "(A+B)+C/D+G+(K/L+M+N)": {"level": 7, "time": 6, "search": 6},
        "a/b/c + d/e/f + g/h/i + j*k*l*m*n": {"sep": 16, "search": 15},
    }
    for e, exp in expected.items():
        rep, ex = explore(e, cfg, samples=20)
        got = {f.key: int(f.Tp) for f in ex.forms}
        check(f"відомі Tp: {e}", all(got[k] == v for k, v in exp.items()), f"отримано {got}")

    # 4) знайдена форма строго краща за всі типові - вона й оптимальна
    rep, ex = explore("a/b/c + d/e/f + g/h/i + j*k*l*m*n", cfg, samples=20)
    check("пошук знайшов форму кращу за всі типові", ex.best.key == "search" and ex.best.Tp == 15)

    # 5) відтворюваність
    r1 = explore(EXPRS[2], cfg, samples=20)[1]
    r2 = explore(EXPRS[2], cfg, samples=20)[1]
    check("результат відтворюваний", [f.Tp for f in r1.forms] == [f.Tp for f in r2.forms])

    # 6) більше пристроїв - не повільніше
    rows = architecture_study(EXPRS[2], [(1, 1, 1), (2, 1, 2), (4, 2, 4), (8, 4, 8)], cfg.times)
    tps = [r["best"].Tp for r in rows]
    check("кількість пристроїв: час не зростає", all(a >= b for a, b in zip(tps, tps[1:])), str(tps))

    # 7) зміна часу операцій
    cfg2 = Config()
    cfg2.times["/"] = Fraction(1)
    cfg2.times["*"] = Fraction(1)
    rep, ex = explore("a/b/c/d/e/f/g/h", cfg2, samples=5)
    check("за однакових часів оптимум не гірший за ЛР 2", ex.best.Tp <= next(f for f in ex.forms if f.key == "level").Tp)

    # 8) некоректні входи
    rep, ex = explore("a++b", cfg, samples=5)
    check("некоректний вираз (ЛР 1)", bool(rep.lab1_issues) and ex is None)
    rep, ex = explore("a/0 + b", cfg, samples=5)
    check("ділення на нуль", bool(rep.zero_div) and ex is None)
    try:
        explore("a^2+b", cfg, samples=5)
        check("операція ^ не підтримується", False, "помилки не було")
    except UnsupportedOp:
        check("операція ^ не підтримується", True)

    print(f"\nУсього: {total}, успішно: {total - failed}, помилок: {failed}")
    return failed


if __name__ == "__main__":
    raise SystemExit(1 if run() else 0)
