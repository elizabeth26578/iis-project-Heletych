from common import *
from query import QUERIES, PREFIX
from reason import EXPERIMENTS
from rdflib import URIRef

raw = load_graph(); g = reason(load_graph())
assert not errors(g)
assert len(raw) == 246 and len(g) == 1103
classes = {s for s in raw.subjects(RDF.type, OWL.Class)}
named = {s for s in classes if isinstance(s, URIRef) and str(s).startswith(str(D))}
inds = {s for s,t in raw.subject_objects(RDF.type) if t in classes and isinstance(s,URIRef) and str(s).startswith(str(D))}
assert len(named)==39 and len(inds)==33
for prop, count in ((OWL.ObjectProperty,11),(OWL.DatatypeProperty,7)):
    props=set(raw.subjects(RDF.type,prop)); assert len(props)==count
    from rdflib import RDFS
    assert all(list(raw.objects(p,RDFS.domain)) and list(raw.objects(p,RDFS.range)) for p in props)
for name in ('Теплова_причина', 'Несправність_охолодження'):
    assert set(g.subjects(RDF.type,D[name])) == {D.Заклинювання_термостата, D.Засмічення_радіатора}
for key in EXPERIMENTS:
    clash = load_graph()
    for trip in EXPERIMENTS[key]: clash.add(trip)
    assert errors(reason(clash)), key
    assert not errors(reason(load_graph()))
for i, expected in enumerate([(0,2),(1,2),(0,3),(2,6),(2,0),(True,True),(3,1)]):
    a,b = [x.query(PREFIX+QUERIES[i][1]) for x in (raw,g)]
    result=tuple(r.askAnswer if r.type=='ASK' else len(list(r)) for r in (a,b))
    assert result==expected, (i+1,result,expected)
print('Усі перевірки пройдено: граф, властивості, означені класи, обидві суперечності, 6 SPARQL-запитів і запит кроку 9.')
