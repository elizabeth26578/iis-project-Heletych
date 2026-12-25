"""Read-only OWL-RL checker. Unknown knowledge is not a logical contradiction."""
from pathlib import Path
from rdflib import Graph, Namespace, RDF, OWL
from owlrl import DeductiveClosure, OWLRL_Semantics
ROOT = Path(__file__).resolve().parents[1]
D = Namespace("http://uzhnu.edu.ua/iis/auto#")
ALIASES = {"запуск": "Утруднений_запуск", "холостий_хід": "Нестабільний_холостий_хід",
           "втрата_потужності": "Втрата_потужності", "перегрів": "Перегрів_двигуна",
           "Check_Engine": "Check_Engine"}
def short(uri): return str(uri).split("#")[-1]
class Ontology:
    def __init__(self):
        self.g = Graph().parse(ROOT/"knowledge/ontology.ttl", format="turtle")
        self.base_classes = len({s for s in self.g.subjects(RDF.type, OWL.Class) if str(s).startswith(str(D))})
        self.base_triples = len(self.g)
        self.g.parse(ROOT/"knowledge/zone_bridge.ttl", format="turtle")
        self.classes = len({s for s in self.g.subjects(RDF.type, OWL.Class) if str(s).startswith(str(D))})
        DeductiveClosure(OWLRL_Semantics).expand(self.g)
        self.causes = sorted({short(s) for s in self.g.subjects(RDF.type,D.Несправність) if str(s).startswith(str(D))})
    def candidates(self, symptom):
        if symptom not in ALIASES: return []
        return sorted({short(c) for c in self.g.subjects(D.спричиняє,D[ALIASES[symptom]])
                       if (c,RDF.type,D.Несправність) in self.g})
    def cause_check(self, cause, symptoms):
        g=self.g
        if (D[cause],RDF.type,D.Несправність) not in g:
            return False, "Не є екземпляром класу Несправність"
        known={short(s) for s in g.objects(D[cause],D.спричиняє)}
        missing=[s for s in symptoms if ALIASES.get(s,s) not in known]
        return (not missing, f"Відомі симптоми: {', '.join(sorted(known)) or 'немає'}; непідтверджені: {', '.join(missing) or 'немає'}")
    def check(self, zone, case):
        g=self.g; code=case.get("dtc_first","?"); sym=case.get("symptom","немає")
        if (D[zone],RDF.type,D.Діагностичний_статус) in g:
            return (code in ("-","?"), "Статус уточнення, а не причина; " +
                    ("підтвердженого префікса немає" if code in ("-","?") else "є відома зона DTC"))
        if (D[zone],RDF.type,D.Діагностична_зона) not in g:
            return False,"Помилка категорії: не діагностична зона"
        prefixes={str(x) for x in g.objects(D[zone],D.префікс_DTC)}
        if code in ("P","B","C","U") and code not in prefixes:
            return False, "Прогноз зони суперечить відомому префіксу DTC"
        if sym=="немає":
            return True,"Зона типізована; симптом для перевірки не надано (не підтвердження причини)"
        if sym not in ALIASES:
            return False,"Симптом поза словником ЛР6 (бракує знань)"
        candidates=[c for c in self.candidates(sym) if (D[c],D.належить_до_зони,D[zone]) in g]
        if not candidates:
            return False,"Немає відомої причини цієї зони з указаним симптомом"
        return True,"Онтологічно сумісні гіпотези: "+", ".join(candidates)
