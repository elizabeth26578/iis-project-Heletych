import numpy as np
from generate import PLAN, build, rules, NUM, NORMAL, FEAT, coverage
from learn import RARE, stress_test

def main():
    d=build(3)
    assert len(d)==1200 and d.cause.value_counts().to_dict()==PLAN
    assert len(FEAT)==7 and not d[FEAT].isna().any().any()
    assert d.equals(build(3))
    assert d.rpm.dtype.kind in 'iu'
    normal={f:(lo+hi)/2 for f,(lo,hi) in NORMAL.items()}
    for code,expected in zip("PBCU",list(PLAN)[:4]):
        assert rules(dict(normal,dtc_first=code,obd="так",symptom="немає"))==expected
    assert rules(dict(normal,dtc_first="-",obd="ні",symptom="запуск"))=="потребує-уточнення"
    assert rules(dict(normal,dtc_first="-",obd="ні",symptom="немає")) is None
    assert rules(dict(normal,dtc_first="?",obd="невідомо",symptom="запуск")) is None
    assert rules(dict(normal,voltage=10,dtc_first="-",obd="ні",symptom="немає"))=="потребує-уточнення"
    seq=[coverage(build(s))["coverage"] for s in (0,3,6,10,15)]
    assert all(a>=b for a,b in zip(seq,seq[1:]))
    a=stress_test()
    assert a["tree"]["correct"]==a["forest"]["correct"]==0
    assert a["rules_correct"]+a["rules_silent"]+a["rules_wrong"]==60
    print("OK: 1200 записів, 5 класів, 7 ознак, відтворюваність, R2–R5/R1/R13/G3, мовчання, покриття і стрес-тест.")
if __name__=="__main__": main()
