"""ЛР 7: генерація від прихованої зони, а не від прогнозу правил."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261130
PLAN = {"двигун-або-акпп": 420, "кузовні-системи": 300, "шасі": 240,
        "взаємодія-електронних-блоків": 100, "потребує-уточнення": 140}
CODES = dict(zip(PLAN, ["P", "B", "C", "U", "-"]))
NUM = ["voltage", "temp", "rpm", "fuel"]
CAT = ["dtc_first", "obd", "symptom"]
FEAT = NUM + CAT
SYMPTOMS = ["запуск", "холостий_хід", "втрата_потужності", "перегрів",
            "Check_Engine", "кузовні_ознаки", "ознаки_шасі", "збій_зв’язку", "немає"]
# Середнє і стандартне відхилення числових ознак; не нормативи виробника.
# voltage (В), temp (°C), rpm (об/хв), fuel (бар).
PROFILE = {
    "двигун-або-акпп": ([(12.4, .6), (96, 10), (720, 175), (2.7, .65)],
                        [.12,.26,.20,.13,.16,.02,.03,.04,.04]),
    "кузовні-системи": ([(12.3, .55), (89, 7), (780, 95), (3.2, .40)],
                        [.08,.03,.03,.02,.07,.61,.04,.07,.05]),
    "шасі": ([(13.2, .65), (90, 7), (790, 100), (3.2, .43)],
             [.04,.04,.08,.02,.08,.04,.60,.05,.05]),
    "взаємодія-електронних-блоків": ([(11.9, .75), (90, 9), (755, 130), (3.1, .50)],
                                      [.12,.07,.07,.02,.12,.14,.08,.33,.05]),
    "потребує-уточнення": ([(12.2, .7), (91, 10), (745, 145), (3.0, .55)],
                           [.22,.22,.13,.07,.08,.08,.05,.07,.08])
}
# Межі умовного експерименту, не загальні норми для реальних авто.
BOUNDS = {"voltage": (9, 16), "temp": (45, 125), "rpm": (300, 1500), "fuel": (0.5, 6)}
NORMAL = {"voltage": (11.8, 14.9), "temp": (70, 105), "rpm": (550, 1000), "fuel": (2.3, 4.5)}
SCALES = dict(zip(NUM, [.04, 1, 12, .035]))

def emit(cause, n, rng):
    params, weights = PROFILE[cause]
    d = pd.DataFrame({f: rng.normal(mu, sd, n) for f, (mu, sd) in zip(NUM, params)})
    d["dtc_first"] = CODES[cause]
    d["obd"] = "ні" if CODES[cause] == "-" else "так"
    d["symptom"] = rng.choice(SYMPTOMS, size=n, p=weights)
    d["cause"] = cause
    return d

def rules(r):
    """Проєкція виходу CLIPS із ЛР4 на один клас для одного DTC.
    R2–R5 (salience 10), R1 (salience 0); R13 виводить
    симптом із параметра зі станом 'відхилення', G3 — гіпотезу без DTC.
    Інші правила формують рекомендації/попередження, не клас.
    Повернення None відрізняється від класу 'потребує-уточнення'.
    """
    mapping = {"P": "двигун-або-акпп", "B": "кузовні-системи",
               "C": "шасі", "U": "взаємодія-електронних-блоків"}
    # R2–R5 -> R1: є факт DTC з розпізнаною першою позицією.
    if r["dtc_first"] in mapping:
        return mapping[r["dtc_first"]]
    # R13: стан параметра формується на вході за умовними межами.
    deviation = any(not lo <= r[f] <= hi for f,(lo,hi) in NORMAL.items())
    # G3: підтверджена відсутність DTC та хоча б один симптом.
    if r["obd"] == "ні" and (r["symptom"] != "немає" or deviation):
        return "потребує-уточнення"
    return None

def observe(clean, sigma=0, seed=7):
    d = clean.copy()
    g = np.random.default_rng(seed)
    for f in NUM:
        lo, hi = BOUNDS[f]
        d[f] = (d[f] + g.normal(0, sigma*SCALES[f], len(d))).clip(lo, hi)
        d[f] = d[f].round(0 if f == "rpm" else 2)
        if f == "rpm": d[f] = d[f].astype(int)
    # Похибка зчитування: базові 4% + 2 процентні пункти на одиницю σ.
    # Непрочитаний код не дорівнює підтвердженій відсутності коду.
    missing = g.random(len(d)) < min(.04 + .02*sigma, .95)
    d.loc[missing, "dtc_first"] = "?"
    d.loc[missing, "obd"] = "невідомо"
    miss_sym = g.random(len(d)) < min(.02 + .008*sigma, .95)
    d.loc[miss_sym, "symptom"] = "немає"
    d["rules"] = [rules(row) for _, row in d.iterrows()]
    return d

def build(sigma=0, seed=7):
    rng = np.random.default_rng(SEED)
    d = pd.concat([emit(c, n, rng) for c,n in PLAN.items()], ignore_index=True)
    d = d.sample(frac=1, random_state=1).reset_index(drop=True)
    return observe(d, sigma, seed)

def coverage(d):
    answered = d.rules.notna()
    right = d.rules.eq(d.cause)
    return {"n": len(d), "answered": int(answered.sum()),
            "coverage": answered.mean(), "conditional": right[answered].mean(),
            "overall": right.mean(), "silent": int((~answered).sum())}

if __name__ == "__main__":
    (ROOT/"data").mkdir(exist_ok=True)
    build(3).to_csv(ROOT/"data/dataset.csv", index=False, encoding="utf-8-sig")
    for s in (0,3,6,10,15):
        m = coverage(build(s))
        print(f"σ={s:2} | відповідей {m['answered']:4}/{m['n']} | покриття {m['coverage']:.1%} | серед відповідей {m['conditional']:.1%} | загальна {m['overall']:.1%}")
