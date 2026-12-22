"""Transparent lexical comparison for a small archived model-pipeline experiment."""
from collections import Counter
import re
import unicodedata


def words(text):
    """Casefold, normalize punctuation, and tokenize words including apostrophes."""
    text=unicodedata.normalize("NFKC",text).casefold().replace("’","'")
    # Explicit equivalence relevant to the recorded idiom, not a general contraction engine.
    text=re.sub(r"\byou're\b","you are",text)
    return re.findall(r"[^\W_]+(?:'[^\W_]+)*",text,flags=re.UNICODE)


def edit_metrics(reference,hypothesis):
    """Minimum word edits; deterministic traceback prefers diagonal, then deletion."""
    ref,hyp=words(reference),words(hypothesis)
    n,m=len(ref),len(hyp)
    dp=[[0]*(m+1) for _ in range(n+1)]
    for i in range(n+1):dp[i][0]=i
    for j in range(m+1):dp[0][j]=j
    for i in range(1,n+1):
        for j in range(1,m+1):
            dp[i][j]=min(dp[i-1][j]+1,dp[i][j-1]+1,
                         dp[i-1][j-1]+(ref[i-1]!=hyp[j-1]))
    i,j=n,m
    s=d=a=0
    while i or j:
        if i and j and dp[i][j]==dp[i-1][j-1]+(ref[i-1]!=hyp[j-1]):
            s+=ref[i-1]!=hyp[j-1]
            i-=1;j-=1
        elif i and dp[i][j]==dp[i-1][j]+1:
            d+=1;i-=1
        else:
            a+=1;j-=1
    return {"reference_words":n,"output_words":m,"substitutions":s,"deletions":d,
            "insertions":a,"edit_distance":dp[n][m],
            "normalized_word_edit_rate":dp[n][m]/n if n else None}


def generation_stats(text):
    tokens=words(text)
    n=len(tokens)
    bigrams=list(zip(tokens,tokens[1:]))
    counts=Counter(bigrams)
    return {"word_count":n,"unique_words":len(set(tokens)),
            "type_token_ratio":len(set(tokens))/n if n else 0.0,
            "repeated_bigram_occurrences":sum(c-1 for c in counts.values()),
            "repeated_bigram_rate":sum(c-1 for c in counts.values())/len(bigrams) if bigrams else 0.0}
