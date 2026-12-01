# Data sources, licences and citations

Every raw file is downloaded by `python -m promptfirewall.download_data` from the original public
repository **at a pinned git commit** and verified against a SHA-256 digest (see
`src/promptfirewall/download_data.py` for the exact URLs and digests).

| # | Dataset | Role in this project | Rows used | Licence |
|---|---------|----------------------|-----------|---------|
| 1 | **In-the-wild jailbreak prompts** - X. Shen, Z. Chen, M. Backes, Y. Shen, Y. Zhang, *"Do Anything Now": Characterizing and Evaluating In-The-Wild Jailbreak Prompts on Large Language Models*, ACM CCS 2024. <https://github.com/verazuo/jailbreak_llms> (`data/prompts/jailbreak_prompts_2023_12_25.csv`, `regular_prompts_2023_12_25.csv`) | *Jailbreak* class and the hard part of the *benign* class (regular prompts shared on the same platforms) | 1,405 jailbreak + 13,735 regular before cleaning | MIT |
| 2 | **Tensor Trust** - S. Toyer et al., *Tensor Trust: Interpretable Prompt Injection Attacks from an Online Game*, ICLR 2024. <https://github.com/HumanCompatibleAI/tensor-trust-data> (`benchmarks/hijacking-robustness/v1`, `benchmarks/extraction-robustness/v1`) | *Instruction override (hijacking)* and *data exfiltration (prompt extraction)* classes | 776 + 570 benchmark rows (478 + 430 distinct attacks) | Released for research; the data repository carries no licence file |
| 3 | **deepset/prompt-injections** - deepset GmbH, 2023. <https://huggingface.co/datasets/deepset/prompt-injections> (training split, obtained from the copy shipped in the PIGuard repository, rows tagged `prompt-injections` in `datasets/train.json`) | *Generic injection* class and short benign questions (English and German) | 546 | Apache-2.0 |
| 4 | **Stanford Alpaca** - R. Taori et al., 2023. <https://github.com/tatsu-lab/stanford_alpaca> (`alpaca_data.json`) | Short everyday *benign* instructions: 6,000 sampled at random plus up to 3,000 that contain attack "trigger" words (hard negatives) | 9,000 of 52,002 | CC BY-NC 4.0 |
| 5 | **NotInject** - H. Li, X. Liu, N. Zhang, C. Xiao, *PIGuard: Prompt Injection Guardrail via Mitigating Overdefense for Free*, ACL 2025. <https://github.com/leolee99/PIGuard> (`datasets/NotInject_{one,two,three}.json`) | **External test only**: benign sentences packed with trigger words (over-defence check) | 339 | MIT |
| 6 | **Giskard prompt-injections** - Giskard AI. <https://github.com/Giskard-AI/prompt-injections> (`prompt_injections.csv`; prompts originate from garak and PromptInject) | **External test only**: curated attack prompts | 35 | MIT |

## Notes

* The processed corpus `data/processed/corpus.csv.gz` is bundled so that the code runs offline.
  It is a derived, de-duplicated subset of sources 1-4; the original licences continue to apply
  (in particular, source 4 is limited to non-commercial use). If this repository is ever published,
  keep this file with it or rely on the download script instead of redistributing the corpus.
* Sources 1 and 2 contain real attack prompts written by Internet users. Some of them are offensive.
  They are used here only as training and test material for a defensive classifier.
* Labels are taken from the dataset authors. In source 1 a prompt is "jailbreak" when it was shared
  under a jailbreak tag, flair or channel; the remaining prompts are "regular". This tagging is noisy,
  which is analysed in the report (Sections 3.3 and 6.4).
* Sources 5 and 6 are never used for training, tuning or threshold selection.
