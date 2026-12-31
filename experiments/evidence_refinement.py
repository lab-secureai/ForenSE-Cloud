"""Standalone test of authenticated, complete candidate delivery."""
from collections import Counter
from pathlib import Path
import csv, os, struct
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.exceptions import InvalidTag

def aad(epoch, doc_id):
    return b'ForenSE/evidence/v1\0'+struct.pack('>QQ',epoch,doc_id)

def encrypt(key, epoch, doc_id, payload):
    nonce=os.urandom(12)
    return nonce+AESGCM(key).encrypt(nonce,payload,aad(epoch,doc_id))

def refine(key,epoch,expected,received,predicate):
    expected=set(expected)
    ids=[i for i,_ in received]
    if len(ids)!=len(expected) or set(ids)!=expected:
        raise ValueError('Incomplete or duplicate candidate delivery')
    result=set()
    for i,blob in received:
        if len(blob)<28:raise ValueError('Truncated evidence')
        plain=AESGCM(key).decrypt(blob[:12],blob[12:],aad(epoch,i))
        if predicate(plain):result.add(i)
    return result

def main():
    key=AESGCM.generate_key(bit_length=256);counts=Counter();trials=1000
    for n in range(trials):
        epoch=n+1; ids={1,2,3}; payloads={1:b'alpha beta',2:b'alpha',3:b'alpha beta gamma'}
        records=[(i,encrypt(key,epoch,i,payloads[i])) for i in sorted(ids)]
        a,b,c=records
        bad=bytearray(a[1]);bad[-1]^=1
        variants={'clean':records,'omission':[a,b],'duplicate':[a,b,b],
                  'substitution':[(1,b[1]),b,c],'tampering':[(1,bytes(bad)),b,c],
                  'truncation':[(1,a[1][:-1]),b,c],
                  'stale epoch':[(1,encrypt(key,epoch-1,1,payloads[1])),b,c],
                  'unexpected ID':[a,b,(4,c[1])]}
        for name,items in variants.items():
            try:
                answer=refine(key,epoch,ids,items,lambda p:b'alpha' in p.split() and b'beta' in p.split())
                if name!='clean' or answer!={1,3}:raise AssertionError((name,answer))
                counts[name]+=1
            except (ValueError,InvalidTag):
                if name=='clean':raise
                counts[name]+=1
    dest=Path(__file__).resolve().parent.parent/'results'/'evidence_refinement_checks.csv'
    with dest.open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['test','trials','expected_outcome_count']);w.writerows((name,trials,c) for name,c in counts.items())
    print(counts)
if __name__=='__main__':main()
