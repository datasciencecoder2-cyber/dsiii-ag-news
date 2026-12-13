import unittest
import numpy as np
from train import make_pipeline, select_config, evaluate_fixed, CLASSES
from preprocessing import normalize
from refinement_v2 import self_test

class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.x=[]; self.y=[]
        for c,word in zip(CLASSES,['government','football','market','computer']):
            for i in range(10): self.x.append(f'{word} {word} news item{i}');self.y.append(c)
    def test_domain_rules(self):
        self_test();self.assertEqual(normalize('<b>U.S.</b> e-mail CAN\'T'), 'usa email can not')
    def test_no_leakage(self):
        p=make_pipeline(5000,(1,2));p.fit(self.x,self.y)
        v=p.named_steps['tfidf'];before=dict(v.vocabulary_);idf=v.idf_.copy();p.predict(['unseenxyz football'])
        self.assertNotIn('unseenxyz',v.vocabulary_);self.assertEqual(before,v.vocabulary_);np.testing.assert_array_equal(idf,v.idf_)
    def test_ngram_and_limit(self):
        p=make_pipeline(5,(1,2));p.fit(self.x,self.y);self.assertLessEqual(len(p.named_steps['tfidf'].vocabulary_),5)
        p=make_pipeline(5000,(1,2));p.fit(self.x,self.y);self.assertIn('football football',p.named_steps['tfidf'].vocabulary_)
    def test_cv_selection(self):
        rows,w=select_config(self.x,self.y,[(5000,(1,1)),(5000,(1,2))],folds=2);self.assertEqual(len(rows),2);self.assertIn(w,rows)
    def test_report(self):
        p=make_pipeline(5000,(1,1));p.fit(self.x,self.y);r,cm,pred=evaluate_fixed(p,self.x,self.y)
        self.assertEqual(cm.shape,(4,4));self.assertEqual(cm.sum(),40);self.assertIn('macro avg',r)

if __name__=='__main__': unittest.main()
