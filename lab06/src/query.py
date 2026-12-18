from common import *

PREFIX = 'PREFIX : <http://uzhnu.edu.ua/iis/auto#>\n'
QUERIES = [
    ('Q1. Теплові причини (означений клас)', '''SELECT ?p WHERE {
      ?p a :Теплова_причина . } ORDER BY ?p'''),
    ('Q2. Можливі причини утрудненого запуску', '''SELECT ?p WHERE {
      :Утруднений_запуск :може_спричинятися ?p . } ORDER BY ?p'''),
    ('Q3. Дії тривалістю понад 35 хв', '''SELECT ?d ?t WHERE {
      ?d a :Дія ; :типова_тривалість ?t . FILTER(?t > 35)
    } ORDER BY DESC(?t) ?d'''),
    ('Q4. Кількість симптомів кожної причини', '''SELECT ?p (COUNT(DISTINCT ?s) AS ?n) WHERE {
      ?p a :Несправність . OPTIONAL { ?p :спричиняє ?s . }
    } GROUP BY ?p ORDER BY DESC(?n) ?p'''),
    ('Q5. Механічні несправності без відомої дії усунення', '''SELECT ?p WHERE {
      ?p a :Механічна_несправність . FILTER NOT EXISTS { ?p :усувається ?d . }
    } ORDER BY ?p'''),
    ('Q6. Чи є причина утрудненого запуску і нестабільного холостого ходу?', '''ASK {
      ?p :спричиняє :Утруднений_запуск, :Нестабільний_холостий_хід . }'''),
    ('Крок 9. Симптоми без відомої причини', '''SELECT ?s WHERE {
      ?s a :Симптом . FILTER NOT EXISTS { ?s :може_спричинятися ?p . }
    } ORDER BY ?s'''),
]

def show(g, query):
    result = g.query(PREFIX + query)
    if result.type == 'ASK':
        print('  ', 'так' if result.askAnswer else 'ні')
    else:
        rows = list(result)
        for row in rows:
            print('  ', ' | '.join(short(v) for v in row))
        print(f'   рядків: {len(rows)}')

if __name__ == '__main__':
    raw = load_graph(); closed = reason(load_graph())
    assert not errors(closed)
    for title, query in QUERIES:
        print('\n--', title)
        print('З виведенням:'); show(closed, query)
        print('Без виведення:'); show(raw, query)
