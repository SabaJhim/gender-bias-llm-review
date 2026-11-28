# Understanding Gendered Stereotype in Large Language Models: A Mini Review on Biasing and Debiasing Techniques

**Fairuz Mubashwera**<sup>1</sup>, S. M. Seefat Alam<sup>2</sup>, Shuvra Das<sup>3</sup>, Md Kishor Morol<sup>3</sup>, Md Jakir Hossen<sup>3,4,\*</sup>, Dip Nandi<sup>3,5</sup>, Mashiour Rahman<sup>3,5</sup>, Abdullah Al Jubair<sup>3,5</sup>

<sup>1</sup> Dept. of CSE, Bangladesh University of Engineering and Technology (BUET), Dhaka, Bangladesh
<sup>2</sup> Dept. of EEE, BUET, Dhaka, Bangladesh
<sup>3</sup> ELITE Research Lab, New York, USA
<sup>4</sup> Faculty of Engineering & Technology, Multimedia University, Melaka, Malaysia
<sup>5</sup> Dept. of CS, American International University-Bangladesh, Dhaka, Bangladesh
<sup>\*</sup> Corresponding author: Md Jakir Hossen

> **Status:** In preparation for journal submission. This repository is the companion to the review: the framework, the summary tables, and the full annotated reading list. A link to the paper will be added once it is public.

---

## Abstract

Large language models (LLMs) are now central to many NLP applications, but they can inherit gender stereotypes from their training data and model design and amplify them in their outputs. This mini review surveys how gendered bias emerges in LLMs, how it is measured, and how it is mitigated. It explains what bias is and why it matters in high-stakes uses such as hiring, translation, and question answering. It presents a taxonomy of gender bias (stereotyping, representation, disparate performance, and exclusionary or derogatory language) and traces the sources of bias across the full pipeline: training data, tokenization, architecture, pretraining, scaling, fine-tuning and alignment, prompt design, inference, evaluation, and deployment. It organizes bias evaluation metrics into three families (embedding-based, probability-based, and generated-text-based) and reviews debiasing strategies at the data, model, alignment, and inference levels. The review's main contribution is a unified framework that connects where gender bias comes from, how it is measured, how it affects downstream tasks, and how it can be reduced. Because different sources of bias need different remedies, no single intervention is sufficient; a combination of debiasing techniques is needed.

## The framework at a glance

```mermaid
flowchart LR
    S["<b>Sources of bias</b><br/>training data · tokenization<br/>architecture · pretraining<br/>scaling · fine-tuning & alignment<br/>prompts & decoding<br/>evaluation & deployment"]
    T["<b>Types of bias</b><br/>stereotyping<br/>representation<br/>disparate performance<br/>exclusionary / derogatory language"]
    M["<b>How it is measured</b><br/>embedding-based<br/>probability-based<br/>generated-text-based"]
    K["<b>Where it shows up</b><br/>text generation · coreference<br/>machine translation · QA<br/>classification & sentiment<br/>multilingual settings"]
    D["<b>How it is reduced</b><br/>data-level · model-level<br/>alignment-level · inference-time"]
    S --> T --> M --> K
    D -. targets .-> S
```

## Contents

1. [Taxonomy of gender bias](#1-taxonomy-of-gender-bias)
2. [Sources of gender bias](#2-sources-of-gender-bias)
3. [Bias evaluation metrics](#3-bias-evaluation-metrics)
4. [Debiasing techniques](#4-debiasing-techniques)
5. [Task-level manifestations](#5-task-level-manifestations)
6. [Full reading list](#6-full-reading-list)
7. [Citation](#citation)

Numbers in brackets, such as [21], match the reference list in the paper and in [`READING_LIST.md`](READING_LIST.md).

## 1. Taxonomy of gender bias

| Type | What it is | Example |
| --- | --- | --- |
| Stereotyping bias | Systematic association of roles, traits, or behaviors with one gender | "Doctor" linked to men and "nurse" to women [[26]](https://doi.org/10.1001/jamanetworkopen.2024.34997) |
| Representation bias | Unequal frequency of gender identities in training data or outputs | Generated stories disproportionately cast one gender as the main character [[27]](https://doi.org/10.1145/3746252.3760969) |
| Disparate performance bias | Accuracy that differs systematically across gender groups | Coreference fails more on anti-stereotypical entities [[21]](https://aclanthology.org/N18-2003/); MT defaults to masculine forms [[28]](https://aclanthology.org/2025.gitt-1.5/) |
| Exclusionary norms & derogatory language | Male-as-default norms; more toxicity or negative sentiment toward some gender groups | Disproportionately affects women and marginalized groups |

## 2. Sources of gender bias

| Pipeline stage | Mechanism | Key references |
| --- | --- | --- |
| Training data | Unequal gendered representation, annotator bias, LLM-generated labels that reproduce stereotypes, Western-centric and historical web data (spatial and temporal bias) | Derner et al. [[29]](https://aclanthology.org/2025.gebnlp-1.39/), Proebsting & Poliak [[30]](https://aclanthology.org/2025.coling-main.389/), Guo et al. [[3]](https://arxiv.org/abs/2411.10915), [[2]](https://ojs.aaai.org/index.php/ICWSM/article/view/35837) |
| Tokenization | BPE over-fragments neopronouns compared with binary pronouns | Ovalle et al. [[31]](https://aclanthology.org/2024.findings-naacl.113/) |
| Model architecture | A small set of attention heads and bottom-layer MLP modules carry disproportionate gender bias | Yang et al. [[5]](https://aclanthology.org/2025.trustnlp-main.18/), Cai et al. [32] |
| Pretraining | Gender–occupation biases in pretraining corpora (e.g., Dolma) are amplified in models (e.g., OLMo); source mix matters | Soldaini et al. [[33]](https://aclanthology.org/2024.acl-long.840/), Thaler et al. [[34]](https://arxiv.org/abs/2411.19240) |
| Model scaling | Upstream bias grows with scale, while some downstream biases can shrink | Ali et al. [[6]](https://arxiv.org/abs/2407.21058), Gallegos et al. [[35]](https://doi.org/10.1162/coli_a_00524) |
| Fine-tuning & alignment | Skewed SFT data; gender-exclusive vs. inclusive wording; RLHF amplifies reward-model bias; safety alignment can over-correct | Ovalle et al. [[36]](https://doi.org/10.1145/3715275.3732196), Bartl & Leavy [[7]](https://aclanthology.org/2024.gebnlp-1.18/), Khreich & Doughman [[37]](https://doi.org/10.1007/s40747-025-01859-z), Christian et al. [[38]](https://arxiv.org/abs/2601.20838), Zhang et al. [[8]](https://aclanthology.org/2025.acl-long.553/) |
| Prompt design & inference | System prompts outweigh user prompts; prompt sensitivity; decoding settings change gendered outputs | Neumann et al. [[39]](https://doi.org/10.1145/3715275.3732038), Gao & Kreiss [[9]](https://aclanthology.org/2025.emnlp-main.342/), Zeng et al. [[40]](https://openreview.net/forum?id=fc9TcAZmKc), Das & Balke [41] |
| Evaluation & deployment | Benchmarks under-represent non-Western and non-binary groups; averaged metrics hide group gaps; feedback loops in deployment | Kraft et al. [[42]](https://aclanthology.org/2025.ijcnlp-long.79/), Sun et al. [[43]](https://aclanthology.org/2022.emnlp-main.245/), Khenissi [44] |

## 3. Bias evaluation metrics

| Family | Metric | What it measures | Reference |
| --- | --- | --- | --- |
| Embedding-based | WEAT | Implicit bias in word-level embeddings | Caliskan et al. [[10]](https://doi.org/10.1126/science.aal4230) |
| | SEAT | WEAT extended to sentence encoders | May et al. [[45]](https://aclanthology.org/N19-1063/) |
| | CEAT | Intersectional bias in contextualized embeddings | Guo & Caliskan [[46]](https://doi.org/10.1145/3461702.3462536) |
| Probability-based | CrowS-Pairs | How often a model prefers the stereotypical sentence of a pair | Nangia et al. [[47]](https://aclanthology.org/2020.emnlp-main.154/) |
| | StereoSet ICAT | Stereotype preference combined with language-modeling quality | Nadeem et al. [[12]](https://aclanthology.org/2021.acl-long.416/) |
| | DisCo | Unexpected occupation–gender correlations | Webster et al. [[48]](https://arxiv.org/abs/2010.06032) |
| | LPBS | Log-probability gap between stereotypical and non-stereotypical completions | Puttick et al. [[49]](https://arxiv.org/abs/2407.18689) |
| Generated-text-based | Regard | Positive or negative regard toward a gender group | Sheng et al. [[50]](https://aclanthology.org/D19-1339/) |
| | HONEST | Share of hurtful sentence completions | Nozza et al. [[51]](https://aclanthology.org/2021.naacl-main.191/) |
| | BOLD | Toxicity, psycholinguistic norms, and gender polarity over 23,679 prompts in 5 domains | Dhamala et al. [[52]](https://arxiv.org/abs/2101.11718) |
| | Toxicity score, sentiment parity | Toxic or negative content directed at a gender group | — |
| | Co-occurrence ratios | How often gendered words co-occur with occupations or traits | Qian et al. [[53]](https://aclanthology.org/P19-2031/) |

## 4. Debiasing techniques

| Level | Technique | Idea | Reference |
| --- | --- | --- | --- |
| Data | Counterfactual data augmentation (CDA) | Train on gender-swapped pairs so the model relies on context, not co-occurrence | Naik et al. [[13]](https://arxiv.org/abs/2311.16362) |
| | Balanced corpus construction | Equalize gender representation across roles, traits, and occupations | Bolukbasi et al. [[4]](https://arxiv.org/abs/1607.06520), Savoldi et al. [[54]](https://aclanthology.org/2021.tacl-1.51/) |
| | Evaluation-grounded data curation | Use the gap between LLM outputs and official statistics to set balancing targets | Bas [[55]](https://arxiv.org/abs/2411.13738) |
| Model | Attention-head masking | Find "bias heads" with a token-to-head contribution score and mask them at inference | Han et al. [[14]](https://arxiv.org/abs/2510.10142) |
| | Causal debiasing | Separate task-relevant signal from spurious gender pathways via causal mediation | Vig et al. [[56]](https://arxiv.org/abs/2004.12265) |
| Alignment | Preference tuning with fairness constraints | Add fairness-aware objectives to fine-tuning or preference optimization | Mousavian et al. [57], Li et al. [[16]](https://arxiv.org/abs/2502.04419) |
| | Reward model redesign | Penalize biased outputs in the RLHF reward | Christian et al. [[38]](https://arxiv.org/abs/2601.20838), Thaler et al. [[34]](https://arxiv.org/abs/2411.19240) |
| Inference | Causally informed prompting (Dual Directional Prompting) | Block spurious mediation paths during generation without removing all gender information | Li et al. [[15]](https://arxiv.org/abs/2403.08743), building on Vig et al. [[56]](https://arxiv.org/abs/2004.12265) |

**Takeaway:** debiasing involves trade-offs. Aggressive debiasing can remove useful gender information or hurt task performance [[17]](https://aclanthology.org/N19-1061/), [[18]](https://doi.org/10.1145/3287560.3287572), [[19]](https://aclanthology.org/W19-3810/), so different sources of bias need different, combined remedies.

## 5. Task-level manifestations

| Task | How gender bias appears | Reference |
| --- | --- | --- |
| Text generation | Gendered roles in stories and autocomplete (men as leaders, women as caregivers) | Lucy & Bamman [[58]](https://aclanthology.org/2021.nuse-1.5/) |
| Coreference resolution | Lower accuracy for feminine and non-binary pronouns | Zhao et al. [[21]](https://aclanthology.org/N18-2003/), Khan et al. [[22]](https://arxiv.org/abs/2508.07111) |
| Machine translation | Defaults to masculine forms between gender-neutral and gender-marked languages | Savoldi et al. [[54]](https://aclanthology.org/2021.tacl-1.51/), Naik et al. [[13]](https://arxiv.org/abs/2311.16362) |
| Question answering | Skewed examples, entity links, and reasoning chains; under-representation of women | Parrish et al. [[23]](https://aclanthology.org/2022.findings-acl.165/), Kraft et al. [[42]](https://aclanthology.org/2025.ijcnlp-long.79/) |
| Classification & sentiment | Unequal error rates; disproportionately negative labels for some groups | Smirnov et al. [[59]](https://arxiv.org/abs/2601.04730) |
| Multilingual & cross-lingual | Bias varies with grammar and culture; transfer to low-resource languages can amplify it | Ding et al. [[24]](https://aclanthology.org/2025.trustnlp-main.36/), Hosain & Morol [[25]](https://aclanthology.org/2025.findings-emnlp.492/) |

## 6. Full reading list

- [`READING_LIST.md`](READING_LIST.md): all 59 cited works, grouped by section, with links.
- [`data/papers.csv`](data/papers.csv): the same list as a spreadsheet (ref, authors, year, title, venue, section, link).

## Citation

If you find this review useful, please cite:

```bibtex
@unpublished{mubashwera2026genderedstereotype,
  title  = {Understanding Gendered Stereotype in Large Language Models: A Mini Review on Biasing and Debiasing Techniques},
  author = {Mubashwera, Fairuz and Alam, S. M. Seefat and Das, Shuvra and Morol, Md Kishor and Hossen, Md Jakir and Nandi, Dip and Rahman, Mashiour and Jubair, Abdullah Al},
  note   = {Manuscript in preparation for journal submission},
  year   = {2026}
}
```

## Contributing

Know a paper on gender bias in LLMs that belongs here? Open an issue with the title, link, and the section it fits (sources, metrics, debiasing, or tasks).

## License

The text, tables, and reading list in this repository are released under [CC BY 4.0](LICENSE). The paper itself is not included until it is published.
