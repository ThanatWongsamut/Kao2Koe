from collections import Counter
import unittest

from experiments.m3_9_auditions import run, review


class CrossStyle(unittest.TestCase):
    def setUp(self):
        self.keys = list(run.d.cast.BRIEFS)[:12]
        self.cards = [dict(key=k,style=s,token=k+s,rows=[dict(sha256=k+str(i)) for i in order])
                      for k,s,order in review.schedule(self.keys)]

    def test_grid(self):
        jobs = run.jobs(self.keys)
        self.assertEqual(Counter(j['language'] for j in jobs),dict(en=36,th=36,ja=36))
        self.assertEqual(len({j['seed'] for j in jobs}),108)
        for k in self.keys:
            group = [j for j in jobs if j['character']==k]
            self.assertEqual(len({j['line'] for j in group}),1)
            self.assertEqual(sorted(Counter(j['prompt'] for j in group).values()),[3,3,3])

    def test_schedule(self):
        self.assertEqual(Counter(c['style'] for c in self.cards[:12]),dict(anime=6,realistic=6))
        for a,b in zip(self.cards[:12],self.cards[12:]):
            self.assertEqual(a['key'],b['key'])
            self.assertNotEqual(a['style'],b['style'])
            self.assertCountEqual(a['rows'],b['rows'])
            self.assertTrue(all(x!=y for x,y in zip(a['rows'],b['rows'])))

    def test_score_by_recording(self):
        answers = []
        for c in self.cards:
            scores = [2 if r['sha256'].endswith('1') else 1 for r in c['rows']]
            answers.append(dict(token=c['token'],scores=scores,pick=scores.index(2)))
        doc = dict(schema=review.SCHEMA,answers=answers)
        self.assertEqual(review.aggregate(review.compare(self.cards,doc))['same_strong'],12)
        answers[0].update(scores=[0]*3,pick=-1)
        answers[1].update(scores=[0]*3,pick=-1)
        answers[13].update(scores=[0]*3,pick=-1)
        answers[2].update(scores=[2]*3,pick=(answers[2]['pick']+1)%3)
        counts = review.aggregate(review.compare(self.cards,doc))
        self.assertEqual([counts[x] for x in ['same','different','neither','one_only','any_strong_shared']],
                         [9,1,1,1,10])
        answers[2]['token']='stale'
        with self.assertRaises(ValueError):
            review.compare(self.cards,doc)

    def test_incomplete(self):
        for ratings,pick in [([None,0,1],2),([True,1,2],2),([0,0,0],0),([0,1,2],1),([2,1,2],-1)]:
            with self.assertRaises(ValueError):
                review.decision(self.cards[0],dict(token=self.cards[0]['token'],scores=ratings,pick=pick))

    def test_published_totals(self):
        from pathlib import Path
        from kao2koe.benchmark import read_json
        report = read_json(Path(run.__file__).with_name('results.json'))
        counts = report['review']
        self.assertEqual(sum(counts[k] for k in ('same','different','one_only','neither')),12)
        for name,value in counts.items():
            self.assertEqual(sum(c[name] for c in report['by_language'].values()),value)
        self.assertEqual(sum(map(sum,report['picks_by_direction'].values())),
                         24-counts['one_only']-2*counts['neither'])
        self.assertEqual(report['audio']['candidates'],36)
        self.assertEqual(report['audio']['raw_takes'],108)
