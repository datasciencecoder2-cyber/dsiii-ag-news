"""Preprocesamiento V2 de la preentrega 2, extraído sin cambiar sus reglas."""
import html, re, unicodedata
import spacy
from refinement_v2 import refine
NEG={'no','not','never','nor','neither'}
ARTIFACTS={'quot','apos','nbsp','amp','lt','gt','mdash','ndash','rsquo','lsquo','rdquo','ldquo','hellip','br'}
ENTITY=re.compile(r'&(?:#\d+|#x[0-9a-f]+|[a-z]+);|(?<!\w)#(?:\d+|x[0-9a-f]+);',re.I)
# AG News also contains malformed numeric HTML entities such as #39;s.
BROKEN=re.compile(r'(?<!&)#(\d+|x[0-9a-fA-F]+);')
TAG=re.compile(r'</?[a-zA-Z][^>]*>')
URL=re.compile(r'\b(?:https?://|www\.)\S+|\b(?:[a-z0-9-]+\.)+(?:com|org|net|edu|gov|co\.uk)\b(?:/\S*)?',re.I)
EMAIL=re.compile(r'\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b',re.I)
TOKEN=re.compile(r'(?=.*[a-z])[a-z0-9]+\Z')
NLP=None
STOP=set()

def normalize(text, audit=None):
    s=unicodedata.normalize('NFKC',str(text))
    s=BROKEN.sub(r'&#\1;',s)
    for _ in range(2): s=html.unescape(s)
    s=TAG.sub(' ',s); s=EMAIL.sub(' ',s); s=URL.sub(' ',s)
    s=ENTITY.sub(' ',s)
    s=refine(s,audit)
    s=s.replace('’',"'").replace('‘',"'").replace('�',' ')
    s=re.sub(r"\bcan't\b",'can not',s,flags=re.I)
    s=re.sub(r"\bwon't\b",'will not',s,flags=re.I)
    s=re.sub(r"n't\b",' not',s,flags=re.I)
    s=re.sub(r"'s\b",' ',s,flags=re.I)
    s=re.sub(r'[^a-zA-Z0-9\s]', ' ',s).lower()
    return ' '.join(s.split())

def from_doc(doc):
    lemmas=[]
    for t in doc:
        v=t.lemma_.lower().strip()
        if t.text.lower()=='reuters': v='reuters'
        if t.text.lower() in {'usa','unitednations','unitedkingdom','email'} or t.text.lower().startswith('ticker'): v=t.text.lower()
        if not v or not TOKEN.fullmatch(v) or v in ARTIFACTS: continue
        lemmas.append(v)
    return lemmas,[v for v in lemmas if v not in STOP or v in NEG]

def preprocess_text(text):
    """Regex + normalización + lematización spaCy + filtrado de stop-words (excepto negaciones)."""
    return ' '.join(from_doc(NLP(normalize(text)))[1])


def initialize():
    global NLP, STOP
    NLP=spacy.load('en_core_web_sm',disable=['ner','parser'])
    STOP=set(NLP.Defaults.stop_words)
    if 'lemmatizer' not in NLP.pipe_names:
        raise RuntimeError('Modelo sin lematizador')
    return NLP

def preprocess_corpus(texts):
    if NLP is None: initialize()
    result=[]
    for i,doc in enumerate(NLP.pipe((normalize(t) for t in texts),batch_size=128),1):
        result.append(' '.join(from_doc(doc)[1]))
        if i%1000==0: print(f'  {i}/{len(texts)}',flush=True)
    if any(not x for x in result): raise ValueError('Documento vacío tras el preprocesamiento')
    return result
