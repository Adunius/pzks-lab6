"""Консольний інтерфейс ЛР 6 (ПЗКС): вибір оптимальної форми розпаралелювання.

    python main.py                          - інтерактивний режим (порожній рядок - вихід)
    python main.py "a/b/c/d"                - один вираз
    python main.py -f exprs.txt             - вирази з файлу (по одному в рядку)

Параметри системи (як у ЛР 5; за замовчуванням 2 суматори, 1 блок віднімання,
2 блоки множення-ділення; + = 1, - = 1, * = 2, / = 4 такти):
    --add N  --sub N  --md N      кількість пристроїв
    --t "+=1,-=1,*=2,/=4"         час виконання операцій
    --mode dynamic|tiers          стратегія керування
Додатково:
    --samples N                   скільки випадкових форм перевірити (за замовчуванням 200)
    --arch                        оптимальна форма для різних конфігурацій системи
    --schedule                    розклад виконання оптимальної форми
    --svg gantt.svg               діаграма Ганта оптимальної форми
    --show raw|chain|level|time|sep|search
                                  показати розклад/діаграму цієї форми замість оптимальної
"""
import sys
from fractions import Fraction
from analyzer import mark_line
from ptree import tree_to_str, op_text
from vector_sim import Config, gantt_text, gantt_svg, UnsupportedOp, _f
from search import explore, architecture_study


def parse_args(argv):
    cfg = Config()
    o = {"mode": "dynamic", "show": None, "svg": None, "samples": 200, "arch": False, "schedule": False,
         "file": None, "expr": []}
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--add": cfg.n_add = int(argv[i + 1]); i += 2
        elif a == "--sub": cfg.n_sub = int(argv[i + 1]); i += 2
        elif a == "--md": cfg.n_md = int(argv[i + 1]); i += 2
        elif a == "--t":
            for part in argv[i + 1].split(","):
                op, val = part.split("=")
                cfg.times[op.strip()] = Fraction(val.strip())
            i += 2
        elif a == "--mode": o["mode"] = argv[i + 1]; i += 2
        elif a == "--svg": o["svg"] = argv[i + 1]; i += 2
        elif a == "--show": o["show"] = argv[i + 1]; i += 2
        elif a == "--samples": o["samples"] = int(argv[i + 1]); i += 2
        elif a == "--arch": o["arch"] = True; i += 1
        elif a == "--schedule": o["schedule"] = True; i += 1
        elif a == "-f": o["file"] = argv[i + 1]; i += 2
        else: o["expr"].append(a); i += 1
    return cfg, o


def show(expr, cfg, o):
    print(f"Вираз: {expr}")
    try:
        rep, ex = explore(expr, cfg, o["mode"], samples=o["samples"])
    except UnsupportedOp as e:
        print(f"Помилка: {e}. Система має лише суматори, блок віднімання та блоки множення-ділення.\n")
        return None
    if rep.lab1_issues:
        print("Вираз некоректний (перевірка з ЛР 1):")
        for line in mark_line(rep._lab1):
            print(line)
        for n, i in enumerate(rep.lab1_issues, 1):
            print(f"{n:>2}. {i}")
        print()
        return None
    if rep.zero_div:
        print("Ділення на нуль - вираз неможливо виконати:")
        for n, (idx, term, den, what) in enumerate(rep.zero_div, 1):
            print(f"{n:>2}. доданок №{idx} «{term}»: {what}, фрагмент «{den}»")
        print()
        return None
    if ex is None:
        print("Обчислень немає: вираз зведено до константи або одного операнда.\n")
        return None

    print(f"Спрощений вираз: {ex.simplified}")
    print(f"Система: {cfg.describe()}")
    print(f"Стратегія: {'динамічне призначення' if o['mode'] == 'dynamic' else 'синхронно по ярусах'}\n")

    base = ex.baseline
    print("Порівняння еквівалентних форм:")
    print(f"  {'№':<3}{'Форма':<36}{'Опер.':>6}{'Ярусів':>7}{'T1':>6}{'Tp':>6}{'S':>7}{'E':>7}{'S0':>7}")
    for k, f in enumerate(ex.forms, 1):
        mark = "*" if f is ex.best else " "
        s0 = float(base.T1 / f.Tp)
        print(f" {mark}{k:<3}{f.name:<36}{f.ops:>6}{f.height:>7}{_f(f.T1):>6}{_f(f.Tp):>6}"
              f"{float(f.S):>7.2f}{float(f.E):>7.2f}{s0:>7.2f}")
    print("  (* - оптимальна форма; S = T1/Tp для цієї форми; S0 = T1(«як записано»)/Tp)")

    b = ex.best
    gain = (1 - float(b.Tp / base.Tp)) * 100
    lvl = next(f for f in ex.forms if f.key == "level")
    gain2 = (1 - float(b.Tp / lvl.Tp)) * 100
    print(f"\nОптимальна форма: «{b.name}»")
    print(f"  Tp = {_f(b.Tp)} тактів; відносно «як записано» ({_f(base.Tp)}) швидше на {gain:.0f}%, "
          f"відносно дерева ЛР 2 ({_f(lvl.Tp)}) на {gain2:.0f}%")
    print(f"  Дерево: {tree_to_str(b.root)}")

    print("\nХід направленого пошуку (старт - дерево ЛР 2):")
    prev = None
    for rnd, k, pol, tp, t1 in ex.trace:
        if rnd == 0:
            print(f"  початок: Tp = {_f(tp)}")
        else:
            kind, txt = ex.nodes[k - 1]
            print(f"  раунд {rnd}: {kind} №{k} «{txt}» -> політика {pol}: Tp = {_f(tp)}, T1 = {_f(t1)}")
    if len(ex.trace) == 1:
        print("  покращень не знайдено: початкова форма вже оптимальна для цієї системи")

    st = ex.random_stats
    if st["n"] > 1:
        print(f"\nДослідження: {st['n']} випадкових еквівалентних форм")
        print(f"  Tp від {_f(st['min'])} до {_f(st['max'])}, у середньому {float(st['mean']):.2f}")
        print(f"  знайдена форма ({_f(ex.forms[-1].Tp)}) краща за {st['worse']}, "
              f"рівна {st['equal']}, гірша за {st['better']} випадкових форм")

    target = b
    if o["show"]:
        target = next((f for f in ex.forms if f.key == o["show"]), b)
    if o["schedule"]:
        print(f"\nРозклад виконання форми «{target.name}»:")
        s = target.sched
        print(f"  {'Операція':<26}{'Пристрій':<9}{'Початок':>8}{'Кінець':>8}")
        for t in sorted(s.tasks, key=lambda t: (t.start, t.unit.name)):
            print(f"  {t.name + ' = ' + t.text:<26}{t.unit.name:<9}{_f(t.start):>8}{_f(t.end):>8}")
        g = gantt_text(s)
        if g:
            print("\nДіаграма Ганта:")
            print(g)
    if o["svg"]:
        with open(o["svg"], "w", encoding="utf-8") as f:
            f.write(gantt_svg(target.sched, title=f"{expr}  ({target.name})"))
        print(f"\nДіаграму Ганта збережено: {o['svg']}")

    if o["arch"]:
        rows = architecture_study(expr, [(1, 1, 1), (2, 1, 2), (4, 2, 4), (8, 4, 8)], cfg.times, o["mode"])
        print("\nОптимальна форма для різних конфігурацій системи (суматори/віднімання/множення-ділення):")
        print(f"  {'Конф.':<8}{'N':>3}{'Tp ЛР 2':>9}{'Tp опт.':>9}{'Виграш':>8}  Оптимальна форма")
        for r in rows:
            g = (1 - float(r["best"].Tp / r["level"].Tp)) * 100
            c = r["cfg"]
            print(f"  {f'{c.n_add}/{c.n_sub}/{c.n_md}':<8}{c.n_units():>3}{_f(r['level'].Tp):>9}"
                  f"{_f(r['best'].Tp):>9}{g:>7.0f}%  {r['best'].name}")
    print()
    return ex


def main(argv):
    cfg, o = parse_args(argv)
    if o["file"]:
        with open(o["file"], encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if line.strip():
                    show(line, cfg, o)
    elif o["expr"]:
        show(" ".join(o["expr"]), cfg, o)
    else:
        print("Введіть арифметичний вираз (порожній рядок - вихід)")
        while True:
            try:
                s = input("> ")
            except EOFError:
                break
            if not s.strip():
                break
            show(s, cfg, o)


if __name__ == "__main__":
    main(sys.argv[1:])
