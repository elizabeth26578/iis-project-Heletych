from pathlib import Path
from rdflib import Graph, Namespace, RDF, OWL
from owlrl import DeductiveClosure, OWLRL_Semantics

ROOT = Path(__file__).resolve().parents[1]
ONTOLOGY = ROOT / 'knowledge' / 'ontology.ttl'
D = Namespace('http://uzhnu.edu.ua/iis/auto#')
ERR = Namespace('http://www.daml.org/2002/03/agents/agent-ont#')
CAUSES = ('Низька_напруга_АКБ', 'Несправність_кола_CKP', 'Пропуск_запалювання',
          'Пропуск_запалювання_циліндр_1', 'Заклинювання_термостата', 'Засмічення_радіатора')

def short(node):
    return str(node).split('#')[-1]

def load_graph(defined=True):
    source = ONTOLOGY.read_text(encoding='utf-8')
    if not defined:
        start, rest = source.split('# BEGIN DEFINED CLASSES', 1)
        _, end = rest.split('# END DEFINED CLASSES', 1)
        source = start + end
    return Graph().parse(data=source, format='turtle')

def reason(g):
    DeductiveClosure(OWLRL_Semantics).expand(g)
    return g

def errors(g):
    return sorted({str(o) for _, _, o in g.triples((None, ERR.error, None))})
