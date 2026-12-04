# Framing dataset (Cook et al. 2025)

`chinese_news_framing_dataset.csv` is from:

> Cook, O., Mu, Y., Yang, X., Song, X., Bontcheva, K. (2025). *A Dataset for Analysing News
> Framing in Chinese Media.* ICWSM 2025. https://arxiv.org/abs/2503.04439

Licence: CC BY-NC-SA 4.0 (as stated by the authors): non-commercial use, with attribution.

It holds 353 article links from Chinese-language outlets, each labelled with the 14 frames of
the Policy Frames Codebook (Card et al. 2015; SemEval-2023 Task 3), in the column `frames`,
and a train/dev/test split. The article text is **not** included. It is fetched with

    python tools/cook_collection/fetch_framing_dataset.py                 # fetch links not fetched yet
    python tools/cook_collection/fetch_framing_dataset.py --retry-failed  # also retry failed links

into `data/cook_collection/framing_articles.sqlite` (never committed: the text is copyrighted). The
current database was copied from the old program's fetch (October 2026): 275 usable articles,
3 too short, 75 failed.

`outlets.tsv` gives each link's outlet name. The cook dataset (`python run.py all --dataset cook`, Plan D) runs them through S1 to S6.
