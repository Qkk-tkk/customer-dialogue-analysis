"""Train a conversation-level Transformer using a locally supplied Chinese encoder."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer
from dialogue import STRATEGIES, metrics

class TurnTransformer(nn.Module):
    def __init__(self, text_width, mode):
        super().__init__()
        self.mode = mode
        self.project = nn.Linear(2*text_width+len(STRATEGIES),64)
        layer = nn.TransformerEncoderLayer(64,4,128,dropout=.1,batch_first=True)
        self.encoder = nn.TransformerEncoder(layer,2)
        self.classifier = nn.Linear(64,1)

    def forward(self, text, tags):
        if self.mode == "text":
            tags = torch.zeros_like(tags)
        if self.mode == "strategy":
            text = torch.zeros_like(text)
        x = self.project(torch.cat([text,tags],dim=1))
        position = torch.arange(len(x))[:,None]
        scale = torch.exp(-np.log(10000)*torch.arange(0,64,2)/64)
        embedding = torch.zeros_like(x)
        embedding[:,0::2] = torch.sin(position*scale)
        embedding[:,1::2] = torch.cos(position*scale)
        # Each forward pass is one variable-length call, without padding between calls.
        encoded = self.encoder((x+embedding).unsqueeze(0))[0]
        return self.classifier(encoded.mean(0)).squeeze(-1)

@torch.no_grad()
def features(turns,tokenizer,backbone):
    if not turns:
        raise ValueError("Empty conversation")
    texts = [turn[k] for turn in turns for k in ("agent","customer")]
    pooled = []
    for i in range(0,len(texts),16):
        tokens = tokenizer(texts[i:i+16],return_tensors="pt",padding=True,truncation=True,max_length=128)
        mask = tokens.attention_mask.unsqueeze(-1)
        pooled.extend((backbone(**tokens).last_hidden_state*mask).sum(1)/mask.sum(1))
    tags = torch.zeros(len(turns),len(STRATEGIES))
    for i,turn in enumerate(turns):
        for tag in turn["tags"]:
            tags[i,STRATEGIES.index(tag)] = 1
    return torch.stack(pooled).reshape(len(turns),-1),tags

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("jsonl")
    parser.add_argument("encoder_dir")
    parser.add_argument("--epochs",type=int,default=6)
    args = parser.parse_args()
    rows = [json.loads(s) for s in Path(args.jsonl).read_text().splitlines() if s.strip()]
    subsets = {s:[i for i,r in enumerate(rows) if r["split"]==s] for s in ("train","test")}
    if any({rows[i]["label"] for i in ids}!={0,1} for ids in subsets.values()):
        raise ValueError("Both classes required in each split")
    groups = [{rows[i]["customer_id"] for i in ids} for ids in subsets.values()]
    if groups[0]&groups[1] or sum(map(len,subsets.values()))!=len(rows):
        raise ValueError("Invalid or overlapping split")
    tokenizer = AutoTokenizer.from_pretrained(args.encoder_dir,local_files_only=True)
    backbone = AutoModel.from_pretrained(args.encoder_dir,local_files_only=True).eval()
    data = [features(r["turns"],tokenizer,backbone) for r in rows]
    for mode in ("text","strategy","both"):
        torch.manual_seed(2026)
        model = TurnTransformer(backbone.config.hidden_size,mode)
        optimizer = torch.optim.AdamW(model.parameters(),lr=.0005)
        rng = np.random.default_rng(2026)
        for epoch in range(args.epochs):
            model.train()
            for i in rng.permutation(subsets["train"]):
                optimizer.zero_grad()
                logit = model(*data[i])
                loss = nn.functional.binary_cross_entropy_with_logits(logit,logit.new_tensor(rows[i]["label"]))
                loss.backward()
                optimizer.step()
        model.eval()
        with torch.no_grad():
            ids = subsets["test"]
            p = np.array([model(*data[i]).sigmoid().item() for i in ids])
            print(mode,metrics(np.array([rows[i]["label"] for i in ids]),p))
        torch.save(model.state_dict(),f"turn_transformer_{mode}.pt")
if __name__ == "__main__":
    main()
