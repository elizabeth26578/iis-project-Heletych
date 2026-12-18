from common import *
import clips
from query import QUERIES, PREFIX

# Відтворюємо шаблон симптом з ЛР 4 та завантажуємо додаткове правило.
env = clips.Environment()
env.build('''(deftemplate симптом (slot авто (type SYMBOL))
  (slot назва (type SYMBOL))
  (slot джерело (allowed-values користувач obd параметр перевірка)))''')
env.load(str(ROOT / 'knowledge' / 'lab06_closed_world.clp'))
g = reason(load_graph()); assert not errors(g)
# Однаковий перелік відомих зв'язків і симптомів у двох системах.
for s in sorted(set(g.subjects(RDF.type, D.Симптом)), key=str):
    env.assert_string(f'(симптом (авто Автомобіль_A) (назва {short(s)}) (джерело перевірка))')
    for p in sorted(set(g.objects(s, D.може_спричинятися)), key=str):
        env.assert_string(f'(причина (симптом {short(s)}) (назва {short(p)}))')
print('SPARQL (відкритий світ):')
for row in g.query(PREFIX + QUERIES[-1][1]): print(' ', short(row[0]))
print('CLIPS (замкнений світ):')
print('  спрацювало правил:', env.run())
for fact in env.facts():
    if fact.template.name == 'потрібна-діагностика': print(' ', fact)
