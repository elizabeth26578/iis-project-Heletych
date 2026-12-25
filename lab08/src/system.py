"""Єдиний вхід: CLIPS + дерево ЛР7 + контроль OWL-RL."""
import clips
import pandas as pd
import numpy as np
from pathlib import Path
from generate import FEAT, NUM, NORMAL, build
from sklearn.model_selection import train_test_split
from learn import model
from onto_check import Ontology
ROOT=Path(__file__).resolve().parents[1]
REFUSE="ПОТРІБНА_ДІАГНОСТИКА"
POLICIES=("правила-перші","модель-перша","вето-правил")
class Trace(clips.Router):
    def __init__(self): super().__init__("trace",40); self.parts=[]
    def query(self,name): return name in ("stdout","wtrace","wdialog","wdisplay")
    def write(self,name,message): self.parts.append(message)
class RuleEngine:
    def __init__(self):
        self.env=clips.Environment(); self.trace=Trace()
        self.env.add_router(self.trace)
        self.env.load(str(ROOT/"knowledge/rules_lr4.clp"))
        self.count=len(list(self.env.rules()))
        self.env.eval("(watch rules)")
    def run(self,case):
        e=self.env; e.reset(); self.trace.parts.clear()
        def fact(template,**slots):
            e.find_template(template).assert_fact(**{k:clips.Symbol(v) if isinstance(v,str) else v for k,v in slots.items()})
        fact("автомобіль",id="A")
        obd=case.get("obd","невідомо")
        fact("obd_стан",авто="A",підключено="так",є_dtc=obd)
        code=case.get("dtc_first","?")
        full=case.get("dtc_code")
        if code in ("P","B","C","U"):
            fact("dtc",авто="A",код=full or code,перша_позиція=code,
                 друга_позиція=int(full[1]) if full and len(full)>1 and full[1] in "0123" else "невідомо")
        sym=case.get("symptom","немає")
        if sym!="немає": fact("симптом",авто="A",назва=sym,джерело="користувач")
        for f in NUM:
            if f in case and pd.notna(case[f]):
                x=float(case[f]); lo,hi=NORMAL[f]
                fact("параметр",авто="A",назва=f,значення=x,стан="норма" if lo<=x<=hi else "відхилення")
        e.run()
        fs=list(e.facts())
        hypotheses=sorted({str(f["зона"]) for f in fs if f.template.name=="гіпотеза"})
        rec=sorted({str(f["дія"]) for f in fs if f.template.name=="рекомендація"})
        warnings=sorted({str(f["текст"]) for f in fs if f.template.name=="попередження"})
        trace=[line.strip() for line in "".join(self.trace.parts).splitlines() if line.startswith("FIRE")]
        return {"rule": hypotheses[0] if len(hypotheses)==1 else None, "hypotheses":hypotheses,
                "trace":trace,"recommendations":rec,"warnings":warnings}
def arbitrate(rule,pred,p,policy,conf):
    confident=pred is not None and p>=conf
    if policy=="правила-перші":
        return (rule,"правила") if rule else ((pred,"модель") if confident else (REFUSE,"відмова"))
    if policy=="модель-перша":
        return (pred,"модель") if confident else ((rule,"правила") if rule else (REFUSE,"відмова"))
    if policy=="вето-правил":
        if rule and pred is not None and rule!=pred: return REFUSE,"відмова"
        return (rule,"правила") if rule else ((pred,"модель") if confident else (REFUSE,"відмова"))
    raise ValueError("Невідома політика")
class Hybrid:
    def __init__(self,clf,conf): self.clf=clf; self.conf=conf; self.rules=RuleEngine(); self.onto=Ontology()
    def evaluate_case(self,case):
        r=self.rules.run(case)
        complete=all(f in case and pd.notna(case[f]) for f in FEAT)
        if complete:
            df=pd.DataFrame([{f:case[f] for f in FEAT}])
            r["model"]=str(self.clf.predict(df)[0]); r["confidence"]=float(self.clf.predict_proba(df).max())
        else: r.update(model=None,confidence=0.)
        r["ontology_candidates"]=self.onto.candidates(case.get("symptom","немає"))
        return r
    def select(self,case,evidence,policy="правила-перші",conf=None):
        c=self.conf if conf is None else conf
        raw,source=arbitrate(evidence["rule"],evidence["model"],evidence["confidence"],policy,c)
        reason="Правило дало гіпотезу" if source=="правила" else (
            f"p={evidence['confidence']:.3f} ≥ {c:.2f}" if source=="модель" else "Конфлікт або недостатньо даних/впевненості")
        rejected=False; onto_reason="Немає висновку для перевірки"
        if raw!=REFUSE:
            ok,onto_reason=self.onto.check(raw,case)
            rejected=not ok
        return {**evidence,"raw":raw,"policy":policy,"source":"відмова" if rejected else source,
                "before_source":source,"answer":REFUSE if rejected else raw,
                "arbitration_reason":reason,"ontology_rejected":rejected,"ontology_reason":onto_reason}
    def diagnose(self,case,policy="правила-перші"):
        return self.select(case,self.evaluate_case(case),policy)
def diagnose(case, policy="правила-перші", conf=1.0):
    """Public function for one structured case; optional telemetry is not invented."""
    d=build(6)
    train,_=train_test_split(d,test_size=.3,random_state=42,stratify=d.cause)
    clf=model("tree").fit(train[FEAT],train.cause)
    return Hybrid(clf,conf).diagnose(case,policy)
if __name__=="__main__":
    import argparse,json
    parser=argparse.ArgumentParser();parser.add_argument("case",help="JSON опис випадку");parser.add_argument("--policy",choices=POLICIES,default=POLICIES[0]);parser.add_argument("--conf",type=float,default=1.0)
    args=parser.parse_args()
    print(json.dumps(diagnose(json.loads(args.case),args.policy,args.conf),ensure_ascii=False,indent=2))
