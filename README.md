# 三创赛客服沟通效果预测

显式沟通策略标签，能否改善对话效果预测？

[查看在线作品](https://vwap-execution-study-fmq.ingeniousmeringue16.chatgpt.site/customer-dialogue.html)

## 做了什么

研究使用 14,082 通企业对话，结合 MacBERT 文本与策略特征，用 Transformer 建模轮次顺序。团队报告中加入策略后 AUC 由 0.7991 升至 0.8179，F1 由 0.8534 升至 0.8638。

## 文件与运行

case-study.pdf 为三页研究案例，含标注流程、消融表和结果解释。

## 结果边界

企业通话在受控环境使用；本仓库提供汇总材料，未公开原始通话或模型训练代码。
