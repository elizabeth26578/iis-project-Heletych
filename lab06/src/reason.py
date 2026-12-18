import argparse
import rdflib, owlrl
from common import *

# Експерименти змінюють тільки копію графа в пам'яті.
EXPERIMENTS = {
    'disjoint': [(D.Низька_напруга_АКБ, D.усувається_механічно, D.Заряджання_АКБ)],
    'functional': [(D.Заміна_термостата, OWL.differentFrom, D.Очищення_радіатора),
                   (D.Заклинювання_термостата, D.усувається_механічно, D.Очищення_радіатора)],
}

def run(title, defined=True, experiment=None):
    g = load_graph(defined)
    for triple in EXPERIMENTS.get(experiment, []):
        g.add(triple)
    before = set(g)
    reason(g)
    errs = errors(g)
    print(f'\n=== {title} ===')
    print(f'трійок: {len(before)} → {len(g)} (виведено {len(g)-len(before)})')
    print('суперечностей:', len(errs))
    for error in errs:
        print('  ⚠', error.replace(str(D), ':'))
    if experiment:
        assert errs, 'Очікувана суперечність не знайдена'
    else:
        assert not errs, 'У базовій онтології є суперечність'
    if not experiment:
        print('\nКласи причин після виведення:')
        for ind in CAUSES:
            cls = sorted(short(c) for c in g.objects(D[ind], RDF.type) if str(c).startswith(str(D)))
            print(f'  {ind}: {", ".join(cls)}')
        checks = [
            (D.Несправність_кола_CKP, RDF.type, D.Несправність),
            (D.Утруднений_запуск, D.може_спричинятися, D.Несправність_кола_CKP),
            (D.Заклинювання_термостата, D.усувається, D.Заміна_термостата),
            (D.Автомобіль_A, D.містить, D.Термостат_A),
            (D.Заміна_термостата, RDF.type, D.Дія),
        ]
        print('\nПеревірка прогнозу (до → після):')
        for t in checks:
            print(f'  {" ".join(map(short, t))}: {t in before} → {t in g}')
            assert t not in before and t in g
        if defined:
            for name in ('Теплова_причина', 'Несправність_охолодження'):
                members = sorted(short(x) for x in g.subjects(RDF.type, D[name]))
                print(f'  {name}: {", ".join(members)}')
                assert members == ['Заклинювання_термостата', 'Засмічення_радіатора']
    return g

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['all','initial','final','disjoint','functional'], default='all')
    args = parser.parse_args()
    print('rdflib', rdflib.__version__, '| owlrl', owlrl.__version__)
    if args.stage in ('all','initial'):
        run('Крок 5. До означених класів', defined=False)
    if args.stage in ('all','final'):
        run('Крок 6. Означені класи')
    if args.stage in ('all','disjoint'):
        run('Крок 7. Неперетинність', experiment='disjoint')
    if args.stage in ('all','functional'):
        run('Крок 7. Функціональність', experiment='functional')
    if args.stage == 'all':
        run('Контроль чистого графа після експериментів')
