"""Відтворюваний експеримент ЛР8. CSV, JSON, графіки й текстовий журнал."""
import json
import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from generate import build, emit, observe, FEAT, PLAN
from learn import model, RARE
from system import Hybrid, REFUSE, POLICIES, ROOT
OUT=ROOT/"results"
OUT.mkdir(exist_ok=True)
def metrics(y,answers):
    y=np.array(y); a=np.array(answers); ok=a!=REFUSE; correct=ok&(a==y)
    return dict(n=len(y),answered=int(ok.sum()),correct=int(correct.sum()),wrong=int((ok&~correct).sum()),
                coverage=float(ok.mean()),accuracy=float(correct.sum()/ok.sum()) if ok.any() else None,
                harm=float((ok&~correct).mean()))
def collect(h,df):
    return [(row.to_dict(),h.evaluate_case(row.to_dict())) for _,row in df.iterrows()]
def summary(df,items,h,conf):
    y=df.cause.tolist(); result={}
    for name,answers in (("лише правила",[ev["rule"] or REFUSE for _,ev in items]),
                         ("лише модель",[ev["model"] for _,ev in items])):
        result[name]=metrics(y,answers)
    details={}
    for policy in POLICIES:
        d=[h.select(c,e,policy,conf) for c,e in items]
        before=metrics(y,[x["raw"] for x in d])
        after=metrics(y,[x["answer"] for x in d])
        result[policy]={**after,"ontology_rejected":sum(x["ontology_rejected"] for x in d),"before":before}
        details[policy]=d
    return result,details
def explain_shap(clf,case):
    df=pd.DataFrame([{f:case[f] for f in FEAT}])
    xx=clf[0].transform(df); est=clf[1]; names=clf[0].get_feature_names_out()
    explainer=shap.TreeExplainer(est); sv=explainer.shap_values(xx)
    pred=clf.predict(df)[0]; k=list(est.classes_).index(pred)
    vals=np.asarray(sv[k])[0] if isinstance(sv,list) else np.asarray(sv)[0,:,k]
    base=float(np.asarray(explainer.expected_value)[k]); prob=float(clf.predict_proba(df)[0,k])
    assert np.isclose(base+vals.sum(),prob,atol=1e-6)
    return {"pred":pred,"base":base,"sum":float(vals.sum()),"prob":prob,
            "contributions":sorted([[str(f),float(v)] for f,v in zip(names,vals)],key=lambda x:-abs(x[1]))}
QUESTIONS=[
("Чому автомобіль не запускається, хоча стартер обертає двигун?","запуск","частково","Відомо, що стартер обертається, але база не розрізняє сценарій обертання без запуску; бракує даних про тиск палива та іскру."),
("Чому автомобіль не запускається і стартер взагалі не реагує?","стартер_не_реагує","ні","Немає окремого поняття відсутності реакції стартера та правил перевірки його кола."),
("Чому двигун працює нестабільно або глохне на холостому ходу?","холостий_хід","так","Відомі ймовірні причини нестабільного холостого ходу; для остаточного діагнозу потрібна перевірка."),
("Які причини можуть спричинити загоряння індикатора Check Engine?","Check_Engine","ні","Індикатор є в онтології, але немає явних причинних зв’язків; потрібен DTC."),
("Чому двигун автомобіля перегрівається під час руху?","перегрів","так","Онтологія містить дві можливі теплові причини; потрібне підтвердження."),
("Чому автомобіль втрачає потужність під час розгону?","втрата_потужності","частково","Відомий пропуск запалювання, але немає окремих знань про режим розгону та альтернативні причини."),
("Що може спричиняти підвищену витрату пального?","витрата_пального","ні","Немає ознаки витрати пального та причинних зв’язків."),
("Чому двигун важко запускається на холодну?","запуск","частково","Відомі загальні причини запуску, але температура довкілля/холодний запуск не моделюються."),
("Що може бути причиною швидкого розряджання акумулятора?","розряд_АКБ","ні","Є низька напруга АКБ, але немає причин швидкого розряду або динаміки заряду."),
("Які перевірки потрібно виконати першими, якщо автомобіль почав рухатися ривками під час розгону?","ривки_розгін","ні","Немає поняття ривків і механізму ранжування взаємопов’язаних перевірок.")]
def questions(h):
    result=[]
    for i,(q,s,status,limit) in enumerate(QUESTIONS,1):
        c={"dtc_first":"?","obd":"невідомо","symptom":s}
        e=h.diagnose(c); cand=e["ontology_candidates"]
        result.append({"n":i,"question":q,"symptom":s,"source":"онтологія" if cand else "відмова",
                       "answer":", ".join(cand) if cand else e["answer"],"status":status,"limit":limit,
                       "arbitration":e["answer"]})
    return result
def save_chart(res):
    fig,axes=plt.subplots(1,2,figsize=(12,4.7),sharey=True)
    names=list(res["A"]);labels=["Правила","Модель","Правила-перші","Модель-перша","Вето правил"]
    for ax,tag in zip(axes,("A","B")):
        vals=[res[tag][n] for n in names]
        x=np.arange(len(names)); cor=[v["correct"]/v["n"]*100 for v in vals]; err=[v["harm"]*100 for v in vals]
        rest=[100-a-b for a,b in zip(cor,err)]
        ax.barh(x,cor,label="Правильно",color="#20856c")
        ax.barh(x,err,left=cor,label="Хибно",color="#cc6155")
        ax.barh(x,rest,left=np.array(cor)+err,label="Відмова",color="#c0c8d2")
        ax.set(yticks=x,yticklabels=labels,xlim=(0,100),xlabel="Частка всіх випадків, %",title=f"Набір {tag}")
        ax.grid(axis="x",alpha=.2);ax.set_axisbelow(True)
    axes[0].invert_yaxis()
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc="lower center",ncol=3,frameon=False)
    fig.tight_layout(rect=(0,.09,1,1));fig.savefig(OUT/"comparison.png",dpi=180);plt.close(fig)
def main():
    d=build(6,seed=7)
    train,test=train_test_split(d,test_size=.3,random_state=42,stratify=d.cause)
    fit,val=train_test_split(train,test_size=.25,random_state=19,stratify=train.cause)
    cal=Hybrid(model("tree").fit(fit[FEAT],fit.cause),.8)
    ci=collect(cal,val); grid=[]
    # Навчальна ціна: 5 одиниць за хибну відповідь, 1 за відмову.
    for conf in (.5,.6,.7,.8,.9,.95,1.0):
        ans=[cal.select(c,e,POLICIES[0],conf)["answer"] for c,e in ci]
        m=metrics(val.cause,ans)
        grid.append({"conf":conf,**m,"cost":(5*m["wrong"]+m["n"]-m["answered"])/m["n"]})
    # Найменша умовна ціна; за рівності обираємо найбільший поріг.
    chosen=min(grid,key=lambda x:(x["cost"],-x["conf"]))["conf"]
    ha=Hybrid(model("tree").fit(train[FEAT],train.cause),chosen)
    tb=train[train.cause!=RARE]
    hb=Hybrid(model("tree").fit(tb[FEAT],tb.cause),chosen)
    b=observe(emit(RARE,60,np.random.default_rng(999)),3,seed=11)
    aitems=collect(ha,test); bitems=collect(hb,b)
    ma,da=summary(test,aitems,ha,chosen); mb,db=summary(b,bitems,hb,chosen)
    # Переконатися, що CLIPS і проєкція ЛР7 еквівалентні.
    assert all((e["rule"] or "")==(c["rules"] or "") for c,e in aitems+bitems)
    def records(df,details):
        rows=[]
        for pol,rs in details.items():
            for (_,case),r in zip(df.iterrows(),rs):
                rows.append({**case.to_dict(),**{k:r[k] for k in ("policy","rule","model","confidence","raw","source","answer","ontology_rejected","ontology_reason")}})
        return pd.DataFrame(rows)
    records(test,da).to_csv(OUT/"A_predictions.csv",index=False,encoding="utf-8-sig")
    records(b,db).to_csv(OUT/"B_predictions.csv",index=False,encoding="utf-8-sig")
    d.to_csv(ROOT/"data/dataset.csv",index=False,encoding="utf-8-sig")
    def sample(which):
        for (case,_),r in zip(aitems,da[POLICIES[0]]):
            if r["source"]==which and r["answer"]==case["cause"]:
                return {"case":case,"result":r,**({"shap":explain_shap(ha.clf,case)} if which=="модель" else {})}
        return None
    exrule=sample("правила"); exmodel=sample("модель")
    if exmodel is None:
        # Демонстрація відповідного модельного висновку на звичайному наборі
        # під модель-першою політикою, якщо правила-перші не делегує.
        for (case,_),r in zip(aitems,da[POLICIES[1]]):
            if r["source"]=="модель" and r["answer"]==case["cause"]:
                exmodel={"case":case,"result":r,"shap":explain_shap(ha.clf,case)};break
    assert exrule and exmodel
    oc=[("Заклинювання_термостата",["перегрів"]),("Засмічення_радіатора",["перегрів"]),
        ("Несправність_кола_CKP",["запуск"]),("Пропуск_запалювання",["перегрів"]),
        ("Очищення_радіатора",["перегрів"])]
    checks=[{"cause":c,"symptoms":s,"accepted":ha.onto.cause_check(c,s)[0],"reason":ha.onto.cause_check(c,s)[1]} for c,s in oc]
    qs=questions(ha)
    stress_max=float(max(e["confidence"] for _,e in bitems))
    payload={"rules":ha.rules.count,"base_classes":ha.onto.base_classes,"classes":ha.onto.classes,
             "base_triples":ha.onto.base_triples,"causes":ha.onto.causes,"sizes":{"all":len(d),"train":len(train),"test":len(test),"fit":len(fit),"validation":len(val),"hold_train":len(tb),"stress":len(b)},
             "hold":RARE,"threshold":chosen,"threshold_grid":grid,"A":ma,"B":mb,
             "stress_max":stress_max,"stress_high":sum(e["confidence"]>=chosen for _,e in bitems),
             "questions":qs,"ontology_checks":checks,"examples":{"rules":exrule,"model":exmodel}}
    (OUT/"metrics.json").write_text(json.dumps(payload,ensure_ascii=False,indent=2,default=str),encoding="utf-8")
    save_chart(payload)
    print(f"CLIPS: {ha.rules.count} правил | OWL: {ha.onto.base_classes} + 2 класи | Поріг: {chosen:.2f} (валідація {len(val)})")
    for tag in ("A","B"):
        print(f"\n=== Набір {tag} ===")
        for name,m in payload[tag].items():
            acc="—" if m["accuracy"] is None else f"{m['accuracy']:.1%}"
            print(f"{name:16s} | покриття {m['coverage']:6.1%} | точність {acc:6s} | шкода {m['harm']:6.1%} | вето OWL {m.get('ontology_rejected','—')}")
    print("\n=== 5 онтологічних перевірок ===")
    for c in checks: print("ПІДТВЕРДЖЕНО" if c["accepted"] else "ВІДХИЛЕНО", c["cause"],c["symptoms"],c["reason"])
    print("\n=== 10 запитань ===")
    for q in qs: print(f"{q['n']:2}. {q['status']:8s} | {q['source']}: {q['answer']}")
    print("\n=== SHAP ===",json.dumps(exmodel["shap"],ensure_ascii=False,indent=2))
    print("\nCLIPS/проєкція ЛР7: збігаються на A та B.")
if __name__=="__main__": main()
