"""Domain-specific rules fitted by inspection of training corpus only."""
import re
from collections import Counter

# Preserve the agency name once, and only collapse explicit repeated bylines.
AGENCY = re.compile(r'\((AP|AFP|Reuters|Canadian Press)\)\s*\.?\s*\1\s*[-–—]', re.I)
# Remove the stock quote navigation boilerplate but retain its ticker.
QUOTE = re.compile(r'\(([^():]+):\s*Quote\s*,\s*Profile\s*,\s*Research\s*\)', re.I)
# Match country acronyms only in their capitalized form; never change pronoun us.
US = re.compile(r'\b(?:U\.S\.?|US)\b\.?')
UN = re.compile(r'\bU\.N\b\.?')
UK = re.compile(r'\bU\.K\b\.?')
EMAIL_WORD = re.compile(r'\be[-‐‑–]mail\b', re.I)
RULES = (
    ('agency', AGENCY, lambda m: ' '+m.group(1)+' - '),
    ('quote', QUOTE, lambda m: ' ticker'+re.sub(r'[^A-Za-z0-9]','',m.group(1)).lower()+' '),
    ('us', US, ' usa '),
    ('un', UN, ' unitednations '),
    ('uk', UK, ' unitedkingdom '),
    ('email', EMAIL_WORD, ' email '),
)

def refine(s, counts=None):
    for name,pattern,repl in RULES:
        s,n=pattern.subn(repl,s)
        if counts is not None: counts[name]+=n
    return s

# Diagnostics on token sequences: exact adjacency, occurrences, not document counts.
TARGETS=('ap ap','afp afp','reuter reuter','reuters reuters','canadian press canadian','press canadian press','u s','e mail','quote profile research','n quote profile')
def targeted_counts(texts):
    c=Counter()
    for s in texts:
        t=s.split()
        for k in (2,3):
            c.update(' '.join(t[i:i+k]) for i in range(len(t)-k+1))
    return {t:int(c[t]) for t in TARGETS}

def self_test():
    assert refine('Title (AP). AP - article')=='Title  AP -  article'
    assert 'Reuters Reuters' not in refine('Title (Reuters). Reuters - article')
    assert 'Canadian Press Canadian Press' not in refine('Title (Canadian Press). Canadian Press - article')
    assert 'tickerktkmbo' in refine('(KTKM.BO: Quote, Profile, Research)')
    assert 'Quote' not in refine('(KTKM.BO: Quote, Profile, Research)')
    assert refine('They told us. US and U.S. officials')=='They told us.  usa  and  usa  officials'
    assert ' email ' in refine('an e-mail arrived')
    assert refine('George W. Bush')=='George W. Bush'
    print('PASS: domain rule tests')
if __name__=='__main__': self_test()
