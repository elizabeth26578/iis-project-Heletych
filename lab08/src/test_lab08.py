import unittest
from generate import build, FEAT
from learn import model
from system import Hybrid, REFUSE, arbitrate, POLICIES
from evaluate import questions, explain_shap
from sklearn.model_selection import train_test_split
class TestHybrid(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d=build(6); tr,te=train_test_split(d,test_size=.3,random_state=42,stratify=d.cause)
        cls.te=te;cls.h=Hybrid(model("tree").fit(tr[FEAT],tr.cause),1.)
    def test_policies(self):
        self.assertEqual(arbitrate("R","M",1, POLICIES[0],1),("R","правила"))
        self.assertEqual(arbitrate("R","M",1, POLICIES[1],1),("M","модель"))
        self.assertEqual(arbitrate("R","M",1, POLICIES[2],1)[0],REFUSE)
        self.assertEqual(arbitrate(None,"M",.8,POLICIES[0],1)[0],REFUSE)
    def test_real_rules(self):
        for _,c in self.te.head(60).iterrows():
            self.assertEqual(self.h.rules.run(c.to_dict())["rule"],c.rules)
    def test_ontology(self):
        o=self.h.onto
        self.assertTrue(o.cause_check("Заклинювання_термостата",["перегрів"])[0])
        self.assertFalse(o.cause_check("Пропуск_запалювання",["перегрів"])[0])
        self.assertFalse(o.cause_check("Очищення_радіатора",["перегрів"])[0])
        self.assertFalse(o.check("двигун-або-акпп",{"dtc_first":"U","symptom":"немає"})[0])
    def test_onto_veto(self):
        r=self.h.diagnose({"dtc_first":"U","obd":"так","symptom":"збій_зв’язку"})
        self.assertEqual(r["rule"],"взаємодія-електронних-блоків")
        self.assertTrue(r["ontology_rejected"]); self.assertEqual(r["answer"],REFUSE)
    def test_missing_input(self):
        r=self.h.diagnose({"dtc_first":"?","obd":"невідомо","symptom":"перегрів"})
        self.assertIsNone(r["model"]); self.assertEqual(r["answer"],REFUSE)
        self.assertIn("Заклинювання_термостата",r["ontology_candidates"])
    def test_questions(self):
        qs=questions(self.h); self.assertEqual(len(qs),10)
        self.assertEqual(sum(x["status"]=="так" for x in qs),2)
    def test_shap(self):
        c=self.te.iloc[0].to_dict(); e=explain_shap(self.h.clf,c)
        self.assertAlmostEqual(e["base"]+e["sum"],e["prob"],places=6)
if __name__=="__main__": unittest.main(verbosity=2)
