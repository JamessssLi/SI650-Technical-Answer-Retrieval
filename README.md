# Technical Answer Retrieval

SI 650 Final Project · Yuxuan Li

This project ranks existing answers to technical questions from Unix & Linux and Android Stack Exchange. It compares ways to represent the question and tests whether adding the original question's title and body helps retrieve useful answers.

## Try a saved query

Download or clone this repository and open a terminal in its folder. With Node.js 18.3 or newer, run:

```sh
node search.mjs --query "Removing Color Codes From Output" --top 5
```

The command prints the saved answer links and ranking scores. It works offline and needs no API key or extra packages. The demo stores the first 10 results for 981 Unix & Linux and 1,010 Android test questions. It can look up saved questions by title or ID.

To try an Android example or browse available Unix & Linux questions:

```sh
node search.mjs --forum android --qid 18297 --top 5
node search.mjs --forum unix --list
```

## Check the reported results

```sh
node verify.mjs
```

The verifier recalculates four ranking metrics from the saved positions and grades of relevant answers for all 77 systems in both forums. It also checks paired score differences, Holm corrections using the archived p-values, and the human audit totals and score changes. Confidence intervals come from the archived analysis. The check uses saved rankings and runs offline.

## Results and code

The selected system combines BM25 and BGE-small using a rewritten query and parent-question context. Its nDCG@10 was 0.4054 on Unix & Linux and 0.3458 on Android. The answer-only BM25 baseline scored 0.0886 and 0.1287, respectively. See the [full test results](results/FULL_METRICS.md).

[Source code](src/) covers preprocessing, retrieval, fusion, reranking, and evaluation. The demo uses saved rankings. The [experiment settings](results/SETTINGS.json) record the systems and evaluation plan. The course ZIP contains the full experiment scripts. Rerunning retrieval from scratch also requires the original data, model checkpoints, and intermediate stage inputs.

Questions and answers come from Stack Exchange through CQADupStack. The demo prints links to the original posts and author profiles when available. [Dataset attribution](Stack_Exchange_Attribution.txt)
