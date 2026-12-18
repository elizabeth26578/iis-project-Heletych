"""Порівняння двох моделей на однаковому стратифікованому тесті."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from generate import ROOT, PLAN, NUM, CAT, FEAT, build, coverage, emit, observe
OUT = ROOT/"results"
OUT.mkdir(exist_ok=True)
LABELS = list(PLAN)
SHORT = ["Двигун/АКПП", "Кузов", "Шасі", "Електронні блоки", "Уточнення"]
RARE = min(PLAN, key=PLAN.get)
LEVELS = (0,3,6,10,15)

def model(kind):
    pre = ColumnTransformer([("num", "passthrough", NUM),
                             ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT)],
                            verbose_feature_names_out=False)
    est = (DecisionTreeClassifier(max_depth=4, random_state=42)
           if kind=="tree" else RandomForestClassifier(n_estimators=200, max_depth=8,
                                                       random_state=42, n_jobs=1))
    return make_pipeline(pre, est)

def evaluate(sigma):
    d = build(sigma)
    tr, te = train_test_split(d, test_size=.3, stratify=d.cause, random_state=42)
    m = coverage(te)
    silent = te.rules.isna().to_numpy()
    scores = {"sigma": sigma, "all": coverage(d), "test": m}
    trained = {}
    for kind in ("tree","forest"):
        clf = model(kind).fit(tr[FEAT], tr.cause)
        pred = clf.predict(te[FEAT])
        scores[kind] = {
            "accuracy": accuracy_score(te.cause,pred),
            "macro_f1": f1_score(te.cause,pred,average="macro",labels=LABELS,zero_division=0),
            "rare_recall": recall_score(te.cause,pred,labels=[RARE],average="macro",zero_division=0),
            "silent_accuracy": accuracy_score(te.cause[silent],pred[silent]) if silent.any() else None,
            "silent_correct": int((te.cause.to_numpy()[silent]==pred[silent]).sum()),
            "report": classification_report(te.cause,pred,labels=LABELS,output_dict=True,zero_division=0)}
        trained[kind] = (clf, te, pred)
    return scores, trained

def stress_test():
    d=build(3)
    tr=d[d.cause!=RARE]
    new=observe(emit(RARE,60,np.random.default_rng(999)),3,seed=11)
    answer={"held":RARE, "n":len(new), "rules_correct":int(new.rules.eq(RARE).sum()),
            "rules_silent":int(new.rules.isna().sum()),
            "rules_wrong":int((new.rules.notna() & new.rules.ne(RARE)).sum())}
    for kind in ("tree","forest"):
        clf=model(kind).fit(tr[FEAT],tr.cause)
        pred=clf.predict(new[FEAT]); conf=clf.predict_proba(new[FEAT]).max(axis=1)
        answer[kind]={"correct":int((pred==RARE).sum()), "confidence":float(conf.mean()),
                      "counts":{str(k):int(v) for k,v in pd.Series(pred).value_counts().items()},
                      "below_08":int((conf<.8).sum()), "max":float(conf.max())}
        new[kind+"_prediction"]=pred; new[kind+"_confidence"]=conf
    new.to_csv(OUT/"stress.csv",index=False,encoding="utf-8-sig")
    return answer

def charts(records, trained, stress):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11})
    x=[r["sigma"] for r in records]
    fig,ax=plt.subplots(figsize=(8.5,4.3))
    for key,label,color in [("coverage","Покриття = точність на всіх","#27639b"),("conditional","Точність серед відповідей","#2a865a")]:
        ax.plot(x,[r["all"][key] for r in records],marker="o",label=label,color=color,linewidth=2)
    ax.set(xlabel="Рівень шуму σ",ylabel="Частка",xticks=x,ylim=(.45,1.04));ax.grid(alpha=.25);ax.legend(loc="lower left")
    fig.tight_layout();fig.savefig(OUT/"coverage.png",dpi=200);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8.5,4.3))
    for key,label,color in [("tree","Дерево рішень","#27639b"),("forest","Випадковий ліс","#a55729")]:
        ax.plot(x,[r[key]["macro_f1"] for r in records],marker="o",label=label,color=color,linewidth=2)
    ax.set(xlabel="Рівень шуму σ",ylabel="Macro-F1",xticks=x,ylim=(.45,1.04));ax.grid(alpha=.25);ax.legend()
    fig.tight_layout();fig.savefig(OUT/"macro_f1.png",dpi=200);plt.close(fig)
    clf,te,pred=trained["tree"]
    names=list(clf[0].get_feature_names_out())
    est=clf[1]
    name_map={"voltage":"Напруга","temp":"Темп.","rpm":"Оберти","fuel":"Тиск",
              "dtc_first":"DTC","obd":"OBD","symptom":"Симпт."}
    pretty=[next((v+n[len(k):] for k,v in name_map.items() if n.startswith(k)),n) for n in names]
    fig,ax=plt.subplots(figsize=(12,7))
    plot_tree(est,feature_names=pretty,class_names=[SHORT[LABELS.index(c)] for c in est.classes_],
              filled=True,rounded=True,impurity=False,proportion=False,fontsize=10,ax=ax)
    fig.tight_layout();fig.savefig(OUT/"tree.png",dpi=200,bbox_inches="tight");plt.close(fig)
    (OUT/"tree.txt").write_text(export_text(est,feature_names=names,max_depth=4),encoding="utf-8")
    fig,ax=plt.subplots(figsize=(8,4.6))
    counts=[stress["tree"]["correct"],stress["forest"]["correct"],stress["rules_correct"]]
    wrong=[60,60,stress["rules_wrong"]]; silent=[0,0,stress["rules_silent"]]
    idx=np.arange(3)
    ax.barh(idx,counts,label="Правильно",color="#2a865a")
    ax.barh(idx,wrong,left=counts,label="Хибно",color="#c45a50")
    ax.barh(idx,silent,left=np.array(counts)+wrong,label="Без відповіді",color="#9aa5b3")
    ax.set(yticks=idx,yticklabels=["Дерево","Випадковий ліс","Правила"],xlabel="Випадки (n=60)",xlim=(0,60))
    ax.invert_yaxis();ax.legend(loc="lower center",bbox_to_anchor=(.5,-.34),ncol=3)
    fig.tight_layout();fig.savefig(OUT/"stress.png",dpi=200,bbox_inches="tight");plt.close(fig)
    cm=confusion_matrix(te.cause,pred,labels=LABELS)
    fig,ax=plt.subplots(figsize=(7.8,5.7)); im=ax.imshow(cm,cmap="Blues")
    ax.set(xticks=range(5),yticks=range(5),xticklabels=SHORT,yticklabels=SHORT,
           xlabel="Прогноз дерева",ylabel="Фактичний клас")
    plt.setp(ax.get_xticklabels(),rotation=28,ha="right")
    for i in range(5):
        for j in range(5): ax.text(j,i,cm[i,j],ha="center",va="center",color="white" if cm[i,j]>cm.max()/2 else "#152943")
    fig.colorbar(im,ax=ax,shrink=.8);fig.tight_layout();fig.savefig(OUT/"confusion.png",dpi=200);plt.close(fig)

def main():
    records=[]; chosen=None
    for s in LEVELS:
        rec, trained=evaluate(s);records.append(rec)
        if s==3: chosen=trained
        t=rec["test"]
        print(f"σ={s:2} | Правила: {t['coverage']:.3f} / {t['overall']:.3f} | Дерево: accuracy {rec['tree']['accuracy']:.3f}, F1 {rec['tree']['macro_f1']:.3f} | Ліс: F1 {rec['forest']['macro_f1']:.3f} | Мовчали {t['silent']} | Дерево правильно {rec['tree']['silent_correct']}")
    stress=stress_test()
    print("\nСтрес-тест:",json.dumps(stress,ensure_ascii=False,indent=2))
    charts(records,chosen,stress)
    (OUT/"metrics.json").write_text(json.dumps({"records":records,"stress":stress},ensure_ascii=False,indent=2),encoding="utf-8")
    print("\nДерево при σ=3:\n"+(OUT/"tree.txt").read_text(encoding="utf-8"))

if __name__=="__main__":
    main()
