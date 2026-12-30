"""Produce fictional service calls solely for exercising the pipeline."""
import json
import random
from pathlib import Path
rng = random.Random(73)
rows = []
for i in range(100):
    clarify,assist = rng.randrange(2),rng.randrange(2)
    label = int(rng.random() < .22+.20*clarify+.28*assist)
    turns = [dict(agent="您好，我是服务专员。",customer="您好。",tags=["坐席自报家门"]),
             dict(agent="请问遇到了什么困难？" if clarify else "我们核对一下记录。",customer="我想了解办理流程。",tags=["询问不还款的原因"] if clarify else []),
             dict(agent="我帮您查询可选方案。" if assist else "感谢您的反馈。",customer="我了解了。",tags=["申请优惠补贴减免"] if assist else [])]
    rows.append(dict(customer_id=f"synthetic-{i}",split="train" if i<75 else "test",label=label,turns=turns))
Path("synthetic.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows))
