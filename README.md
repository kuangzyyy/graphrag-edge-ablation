# Graph-RAG 路径的逐边消融实验

在 400 道 HotpotQA Dev Distractor 题上比较五种路径排序方法。每题选三条两跳路径，再分别在单条路径和三条路径的证据并集上做删边实验。

## 复现

使用 Python 3.12，程序只依赖标准库。下载 [HotpotQA Dev Distractor v1](https://huggingface.co/datasets/RAGLAB/data/resolve/main/eval_datasets/HotPotQA/hotpot_dev_distractor_v1.json)，把文件放在仓库根目录。该文件由 [HotpotQA 项目](https://hotpotqa.github.io/) 发布，下载链接为镜像。程序会校验原始 JSON 的 SHA-256，随后按题号排序并以固定种子 50 抽取 400 道题。

```sh
python run.py --data hotpot_dev_distractor_v1.json --out results
python plot_results.py results/summary.json --out negative_gain.tex
```

- `graph_reader.py` 实现 BM25 检索、证据图和固定词法阅读器。
- `run.py` 比较五种排序，保存 `results/summary.json` 和 `results/per_question.jsonl`。后者记录各题的入选路径及逐边消融结果。
- `plot_results.py` 从汇总结果读取 BM25 和 IG-del 的第二跳负增益比例，生成论文图 1 的 LaTeX 图形。将输出放到论文的 `paper/figures/negative_gain.tex` 后重新编译即可。

核对论文里的两道例题时，可在 `results/per_question.jsonl` 中搜索 `AnnoZero had a collaborator` 和 `What is Opry Mills`，查看对应题目的路径和删边结果。
