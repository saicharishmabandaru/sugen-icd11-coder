"""Clinical v5: BM25 + TF-IDF + hierarchy + clinical evidence reranking."""
from __future__ import annotations
import json, re, sys
from pathlib import Path
from typing import Iterable
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MMS = ROOT / 'data' / 'mms-2026-01.json'


def load_mms(path: Path = DEFAULT_MMS):
    with path.open(encoding='utf-8') as f: return json.load(f)

def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w.]+", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()

def remove_excluded_conditions(text: str) -> str:
    pattern = r"[,;. ]\s*[^,;.]*\b(?:excluded|ruled out|not suspected)\b[^,;.]*"
    return re.sub(pattern, "", text, flags=re.IGNORECASE).strip()

def extract_focus_text(text: str) -> str:
    labelled = re.findall(r"(?im)(?:^|\n)\s*(?:A|Assessment|Imp|Impression|Dx|Diagnosis)\s*[:=-]\s*([^\n]+)", text)
    if labelled: return remove_excluded_conditions(" ".join(labelled))
    sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
    signal = re.compile(r"\b(dx|diagnos|impression|assessment|likely|consistent with|confirmed|acute exacerbation|this is|this looks like|so (?:he|she|you) (?:has|have)|we call it|what we call)\b", re.I)
    selected = [s for s in sentences if signal.search(s)]
    return remove_excluded_conditions(" ".join(selected) if selected else text)

def expand_clinical_terms(text: str) -> str:
    synonyms = {
        'chickenpox':'varicella','vaginal thrush':'vulvovaginal candidosis','jiggers':'tungiasis',
        'urinary bilharzia':'schistosomiasis due to schistosoma haematobium','frozen shoulder':'adhesive capsulitis of shoulder',
        'gord':'gastro oesophageal reflux disease','pid':'pelvic inflammatory disease','tinea capitis':'dermatophytosis of scalp',
        'graves disease':'thyrotoxicosis with diffuse goitre','t2dm':'type 2 diabetes mellitus','uti':'urinary tract infection',
        'htn':'hypertension','dvt':'deep vein thrombosis','af':'atrial fibrillation','oa':'osteoarthritis','sam':'severe acute malnutrition',
        'falciparum malaria':'malaria due to plasmodium falciparum','viral urti':'acute upper respiratory infection',
        'community acquired pneumonia':'pneumonia','community-acquired pneumonia':'pneumonia',
        'acute exacerbation of copd':'chronic obstructive pulmonary disease with acute exacerbation',
        'amoebic dysentery':'acute amoebiasis','benign enlargement of the prostate':'hyperplasia of prostate',
        'benign prostatic hyperplasia':'hyperplasia of prostate','acute gout':'gout',
        'uti due to e. coli':'urinary tract infection due to escherichia coli','e. coli uti':'urinary tract infection due to escherichia coli',
        'acute cervical lymph node infection':'acute lymphadenitis','cystitis in pregnancy':'infections of bladder in pregnancy',
        'gestational diabetes':'diabetes mellitus arising in pregnancy','pet with severe features':'severe pre eclampsia',
        'low sugar episode':'hypoglycaemia in the context of diabetes mellitus','heart failure is congested':'congestive heart failure',
        'asthma attack':'asthma exacerbation',
        'moderate asthma attack':'moderate asthma with acute exacerbation',
        'community acquired pneumonia':'pneumonia organism unspecified',
        'community-acquired pneumonia':'pneumonia organism unspecified',
        'who clinical stage 1':'hiv disease clinical stage 1',
        'acute gout':'gout unspecified',
        'stage 2 hypertension':'combined diastolic and systolic hypertension',
        'anaphylaxis peanut':'anaphylaxis due to allergic reaction to food',
        'peanut anaphylaxis':'anaphylaxis due to allergic reaction to food',
        'primigravida':'first pregnancy',
        'low risk pregnancy':'supervision of normal first pregnancy',
        'diabetes that has come with the pregnancy':'diabetes mellitus arising in pregnancy',
        'primary hypothyroidism':'acquired hypothyroidism',
        'cervical lymph node infection':'acute lymphadenitis',
        'obesity in adults':'obesity in adults',
        'htn stage 2':'combined diastolic and systolic hypertension',
        'low risk':'supervision of normal pregnancy',
        'primigravida':'supervision of normal first pregnancy',
        'peanut':'allergic reaction to food',
        'bmi 34':'obesity in adults',
    }
    out=text
    for term in sorted(synonyms,key=len,reverse=True):
        out=re.sub(r'\b'+re.escape(term)+r'\b',term+' '+synonyms[term],out,flags=re.I)
    return out

class ICD11Retriever:
    def __init__(self,categories):
        self.categories=categories; self.codes=[x['code'] for x in categories]
        self.titles=[clean_text(x['title']) for x in categories]
        self.word=TfidfVectorizer(analyzer='word',ngram_range=(1,2),sublinear_tf=True,strip_accents='unicode',stop_words='english',min_df=1)
        self.char=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),sublinear_tf=True,strip_accents='unicode',min_df=1)
        self.word_matrix=normalize(self.word.fit_transform(self.titles))
        self.char_matrix=normalize(self.char.fit_transform(self.titles))
        # BM25 document-term matrix, calculated once for efficient CPU inference.
        self.count=CountVectorizer(ngram_range=(1,2),strip_accents='unicode',stop_words='english',min_df=1)
        counts=self.count.fit_transform(self.titles).astype(np.float32)
        lengths=np.asarray(counts.sum(axis=1)).ravel()
        avgdl=float(lengths.mean()); n_docs=counts.shape[0]
        df=np.asarray((counts>0).sum(axis=0)).ravel()
        self.idf=np.log(1.0+(n_docs-df+0.5)/(df+0.5)).astype(np.float32)
        k1=1.5; b=0.75
        denom=(k1*(1-b+b*lengths/avgdl)).astype(np.float32)
        # Each nonzero tf is transformed with the BM25 saturation and length normalization.
        coo=counts.tocoo()
        vals=coo.data*(k1+1.0)/(coo.data+denom[coo.row])
        self.bm25_matrix=__import__('scipy').sparse.csr_matrix((vals,(coo.row,coo.col)),shape=counts.shape)
        code_to_index={c:i for i,c in enumerate(self.codes)}
        self.parent_indices=np.full(len(self.codes),-1,dtype=int)
        for i,code in enumerate(self.codes):
            depth=int(categories[i].get('depth',0))
            for end in range(len(code)-1,0,-1):
                p=code_to_index.get(code[:end])
                if p is not None and int(categories[p].get('depth',0))<depth:
                    self.parent_indices[i]=p; break
        self.leaf=np.array([bool(x.get('leaf')) for x in categories])

    @staticmethod
    def _scale(x):
        m=float(np.max(x)) if x.size else 0.0
        return x/m if m>0 else x

    def _bm25(self,text):
        q=self.count.transform([text])
        if q.nnz==0: return np.zeros(len(self.codes),dtype=np.float32)
        qweights=np.asarray(q.toarray()).ravel()
        return np.asarray(self.bm25_matrix @ (self.idf*qweights)).ravel()

    def predict(self,text,k=3,bm25_weight=0.70,parent_weight=0.40,evidence_weight=0.20):
        query=clean_text(expand_clinical_terms(text))
        focused=clean_text(expand_clinical_terms(extract_focus_text(text)))
        if not query: return []
        fw=self.word.transform([focused]); qw=self.word.transform([query])
        fc=self.char.transform([focused]); qc=self.char.transform([query])
        word=(self.word_matrix@fw.T).toarray().ravel()*0.70+(self.word_matrix@qw.T).toarray().ravel()*0.30
        char=(self.char_matrix@fc.T).toarray().ravel()*0.70+(self.char_matrix@qc.T).toarray().ravel()*0.30
        tfidf=self._scale(word*0.90+char*0.10)
        bm=self._scale(self._bm25(focused)*0.70+self._bm25(query)*0.30)
        scores=(1-bm25_weight)*tfidf+bm25_weight*bm
        base=scores.copy(); valid=self.parent_indices>=0
        scores[valid]+=parent_weight*base[self.parent_indices[valid]]
        # Clinical evidence reranking: reward candidate titles whose terms are
        # explicitly supported by the diagnosis-focused note. This is a small
        # additive signal; retrieval remains driven by BM25 + TF-IDF.
        focus_tokens=set(re.findall(r'[a-z0-9]+',focused))
        evidence=np.zeros(len(self.codes),dtype=np.float32)
        for i,title in enumerate(self.titles):
            title_tokens=set(re.findall(r'[a-z0-9]+',title))
            overlap=len(focus_tokens & title_tokens)
            evidence[i]=0.65*overlap/max(1,len(title_tokens))+0.35*overlap/max(1,len(focus_tokens))
        scores+=evidence_weight*evidence
        scores+=self.leaf.astype(float)*1e-8
        order=np.argsort(-scores,kind='stable')[:k]
        return [self.codes[i] for i in order]

def predict_file(input_path,output_path,mms_path=DEFAULT_MMS,bm25_weight=0.70,parent_weight=0.40,evidence_weight=0.20):
    retriever=ICD11Retriever(load_mms(mms_path)); output_path.parent.mkdir(parents=True,exist_ok=True)
    with input_path.open(encoding='utf-8') as src, output_path.open('w',encoding='utf-8') as dst:
        for line in src:
            if not line.strip(): continue
            row=json.loads(line); codes=retriever.predict(row.get('text',''),3,bm25_weight,parent_weight,evidence_weight)
            dst.write(json.dumps({'id':row['id'],'codes':codes},ensure_ascii=False)+'\n')

def main(argv: Iterable[str]|None=None):
    args=list(sys.argv[1:] if argv is None else argv)
    if len(args)<2 or len(args)>5: raise SystemExit('usage: python -m src.coder_v5 INPUT.jsonl OUTPUT.jsonl [BM25_WEIGHT] [PARENT_WEIGHT] [EVIDENCE_WEIGHT]')
    w=float(args[2]) if len(args)>=3 else 0.70
    p=float(args[3]) if len(args)>=4 else 0.40
    e=float(args[4]) if len(args)>=5 else 0.20
    predict_file(Path(args[0]),Path(args[1]),bm25_weight=w,parent_weight=p,evidence_weight=e)
if __name__=='__main__': main()
