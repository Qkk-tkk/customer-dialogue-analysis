"""Train a turn-attention classifier from de-identified, pre-tagged JSONL calls."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

STRATEGIES = "坐席自报家门 核实预留信息 影响征信 额度清零 引用法律条例 性质升级 起诉会有记录 时间压力 联系第三方联系人 保持后续电话畅通 要求一次结清 取消合作 催收合法合规 告知欠款状况 报警安抚 投诉安抚 自杀安抚 一般安抚 询问不还款的原因 申请优惠补贴减免".split()

def encode(turns, mode):
    if not turns:
        raise ValueError("Empty conversation")
    features = np.zeros((len(turns),150))
    for i,turn in enumerate(turns):
        if mode != "strategy":
            for speaker,text in (("agent",turn["agent"]),("customer",turn["customer"])):
                for j in range(len(text)):
                    token = (speaker+text[j:j+2]).encode()
                    k = int.from_bytes(hashlib.sha256(token).digest()[:4],"little")%128
                    features[i,k] += 1
            features[i,:128] /= max(1,np.linalg.norm(features[i,:128]))
        if mode != "text":
            for tag in turn["tags"]:
                features[i,128+STRATEGIES.index(tag)] = 1
        features[i,-2:] = [(i+1)/len(turns),1]
    return features

def forward(x, direction, weights, bias):
    scores = x @ direction
    attention = np.exp(scores-scores.max())
    attention /= attention.sum()
    pooled = attention @ x
    prob = 1/(1+np.exp(-np.clip(pooled@weights+bias,-40,40)))
    return prob,attention,pooled

def train(samples):
    rng = np.random.default_rng(2026)
    direction,weights = rng.normal(0,.02,(2,150))
    bias = 0.
    for epoch in range(60):
        for idx in rng.permutation(len(samples)):
            x,y = samples[idx]
            p,a,h = forward(x,direction,weights,bias)
            step = .08*(p-y)/(1+epoch/30)
            direction -= step * ((a*((x-h)@weights)) @ x)
            weights -= step*h
            bias -= step
    return direction,weights,bias

def metrics(y,p):
    pos,neg = p[y==1],p[y==0]
    if not len(pos) or not len(neg):
        raise ValueError("Test split must contain both labels")
    auc = np.mean([np.mean((s>neg)+.5*(s==neg)) for s in pos])
    decisions = p>=.5
    f1 = 2*np.sum(decisions & (y==1))/(sum(decisions)+sum(y))
    return {"auc":round(float(auc),4),"f1":round(float(f1),4)}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl")
    args = parser.parse_args()
    rows = [json.loads(s) for s in Path(args.jsonl).read_text().splitlines() if s.strip()]
    groups = {}
    for r in rows:
        if r["split"] not in ("train","test") or r["label"] not in (0,1):
            raise ValueError("Invalid split or label")
        if groups.setdefault(r["customer_id"],r["split"]) != r["split"]:
            raise ValueError("Customer appears in both splits")
    for mode in ("text","strategy","both"):
        sets = {s:[(encode(r["turns"],mode),r["label"]) for r in rows if r["split"]==s] for s in ("train","test")}
        if len({y for _,y in sets["train"]})!=2:
            raise ValueError("Training requires both labels")
        model = train(sets["train"])
        preds = np.array([forward(x,*model)[0] for x,_ in sets["test"]])
        print(mode,metrics(np.array([y for _,y in sets["test"]]),preds))
if __name__ == "__main__":
    main()
