# Predicting League of Legends Match Outcomes with Draft and Early-Game Statistics

## Cover Page

**Student:** Angel Antonio Villar Nolasco

**Course:** ITCS 3156

**Instructor:** Li Yang  

**Date:** 2 December 2026

## Introduction

League of Legends is a team-based strategy game in which two teams of five players each control champions and try to destroy the opposing team’s Nexus to win (Riot Games). Before play, teams select champions (“picks”) and remove champions from the selection (“bans”); matches identify the teams as Blue and Red. The model’s early-game inputs summarize combat and progress: kills are champion takedowns, deaths are player eliminations, and assists credit participation in a takedown. Gold and experience measure resources and progression, while creep score (CS) counts minions and neutral monsters killed. First blood identifies which side earns the match’s first champion takedown.

League of Legends matches have two potentially useful prediction points: champion select, before play begins, and the early game, once teams have accumulated measurable advantages. This project asks: **How accurately can match outcomes be predicted from team drafts alone, and how much does prediction improve when 10- or 15-minute team statistics are available?**

The project implements a web app that estimates the probability of a Blue-side or Red-side victory. It offers Logistic Regression and Random Forest models at each of three stages: pre-match, 10 minutes, and 15 minutes. A pre-match estimate uses only champion picks and bans. The later estimates add selected early-game statistics. The project is intended as an educational comparison, not a guarantee of match outcomes.

## Related Work

Public League of Legends prediction projects illustrate different ways to define the prediction task. Minhat describes a neural-network approach based on individual players’ performance in previous matches, rather than only the current match’s draft or early-game state (Minhat). Karyekar’s repository describes analyzing 7,620 professional matches with 57 variables and reports 82% accuracy using Logistic Regression and other techniques (Karyekar). That reported score is not directly comparable to this project because the datasets, features, prediction points, and evaluation procedures may differ. These GitHub projects provide useful implementation examples, but they are not peer-reviewed studies.

## Data and Exploration

The team-centered and player-centered CSV files for 2025 and 2026 were downloaded from ChainCC’s free data page. Together they contain 20,010 unique matches: 40,020 team-side records (two per match) and 200,100 player records (ten per match). Within each year, the team and player files contain matching match IDs, and no match IDs overlap between years (ChainCC). The team file supplies the result, side, champion picks and bans, and match-level fields. The player file supplies player statistics and 10- and 15-minute snapshots.

The Zenodo dataset *League of Legends Match Data at Various Time Intervals* was also reviewed. Its `full_data_100.csv` contains end-of-match information, so it was not used as a model input: final-match statistics would not be available for the app’s pre-match or early-game predictions (Silva Junior and Campelo). The champion reference dataset from Kaggle was reviewed but not used for model features because its champion coverage is incomplete relative to the match data (“League of Legends Champions Dataset”).

The models use only matches with complete drafts: five picks and five bans for each side. This leaves 19,553 matches for pre-match training. For the snapshot stages, both teams must also have complete player-level statistics at the selected minute. The resulting datasets contain 18,566 10-minute matches and 18,567 15-minute matches. The combined data exceeds the assignment’s approximately 10,000-sample target; the report uses the actual filtered counts.

| Prediction stage | Matches retained | Encoded features | Blue wins | Blue win rate |
|---|---:|---:|---:|---:|
| Pre-match draft | 19,553 | 691 | 10,446 | 53.42% |
| 10-minute snapshot | 18,566 | 698 | 9,935 | 53.51% |
| 15-minute snapshot | 18,567 | 698 | 9,936 | 53.51% |

**Figure 1. Sample retention after completeness filters.** The combined 2025–2026 source files contain 20,010 unique matches. Snapshot counts are lower because rows with missing required statistics are excluded.

![Bar chart showing the raw and retained match counts by prediction stage](./sample-counts.svg)

The target is whether Blue side won (`1`) or lost (`0`). Blue won approximately 53.4–53.5% of the retained matches, so a classifier that always predicts Blue would already achieve about 53.4–53.5% accuracy. This baseline is included when interpreting the model scores.

## Preprocessing and Feature Engineering

The loader joins the two match datasets by `game_id` and checks that their match-ID sets agree. It excludes incomplete drafts from every stage, and excludes snapshot matches if either side is missing any required player statistic. Missing values are therefore handled by filtering incomplete examples rather than filling them with invented values. Final-match statistics and the result label are not included as features.

For the draft-only stage, the model represents each selected champion as a side- and action-specific categorical feature (for example, Blue pick versus Red ban). `DictVectorizer` converts the feature dictionaries to sparse numeric vectors. Because each selected champion is represented by a separate numeric indicator, the result is a sparse set of binary columns for the observed side/action/champion combinations (Scikit-learn Developers, “DictVectorizer”). The resulting training vocabulary contains 691 features for the draft model.

For each snapshot, the five players’ values are summed by team for kills, deaths, assists, gold, experience, and creep score. The model then uses the Blue-minus-Red difference for each statistic, plus the first-blood side, for seven additional numeric features. Positive differences indicate a Blue-side lead. These produce 698 encoded features at both 10 and 15 minutes. Logistic Regression uses `MaxAbsScaler`, which preserves sparse data; Random Forest uses the sparse vectorized features without scaling because tree splits do not depend on feature magnitude.

**Known limitation—first-blood timing:** The available match files record which side eventually got first blood, but do not include its timestamp. The snapshot models retain first-blood side as an input, and the supplied data cannot verify whether it was known by each 10- or 15-minute snapshot. In matches where first blood happened later, this feature contains information that would not yet be available to a live prediction and may make snapshot results optimistic. Because no timestamped dataset was available for this project, this limitation is acknowledged and the in-game metrics are reported with that caveat.

## Models and Experimental Setup

Logistic Regression is the linear baseline. It models the relationship between the encoded inputs and the probability of a Blue-side win, and is useful as a relatively simple comparison model (Scikit-learn Developers, “Logistic Regression”). The Random Forest model combines decision trees and can represent non-linear relationships and interactions between champion indicators and numeric statistics (Scikit-learn Developers, “Ensembles”).

Both algorithms are trained separately for all three prediction stages. Logistic Regression uses a maximum of 1,000 iterations. Random Forest uses 120 trees, `max_features="sqrt"`, `min_samples_leaf=4`, and `class_weight="balanced_subsample"`. The test set is a stratified 20% random holdout (`random_state=42`); both algorithms use the same split at each stage. The remaining 80% is used to fit each evaluation model. Accuracy and the additional metrics below are calculated on the held-out matches.

Accuracy is the share of correct predictions. Balanced accuracy averages recall across Blue wins and Red wins, reducing the effect of the modest Blue-side advantage. Precision, recall, and F1 are reported for Blue wins at the default 0.5 probability threshold. Log loss and Brier score assess probability predictions; lower values are better. The reported win percentages are model probabilities and are not separately calibrated.

## Results

| Stage | Algorithm | Test matches | Accuracy | Balanced accuracy | Blue precision | Blue recall | Blue F1 | Log loss | Brier |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pre-match | Logistic Regression | 3,911 | 0.549 | 0.542 | 0.569 | 0.640 | 0.603 | 0.699 | 0.252 |
| Pre-match | Random Forest | 3,911 | 0.548 | 0.543 | 0.572 | 0.611 | 0.591 | 0.687 | 0.247 |
| 10 minutes | Logistic Regression | 3,714 | 0.698 | 0.695 | 0.711 | 0.732 | 0.722 | 0.573 | 0.196 |
| 10 minutes | Random Forest | 3,714 | 0.700 | 0.699 | 0.723 | 0.712 | 0.718 | 0.573 | 0.195 |
| 15 minutes | Logistic Regression | 3,714 | 0.740 | 0.737 | 0.749 | 0.773 | 0.761 | 0.516 | 0.173 |
| 15 minutes | Random Forest | 3,714 | 0.736 | 0.736 | 0.760 | 0.742 | 0.751 | 0.519 | 0.173 |

**Figure 2. Held-out accuracy by prediction stage and algorithm.** The dashed line marks the approximate Blue-side majority-class baseline. The vertical axis begins at 50% to make differences visible.

![Grouped bar chart comparing Logistic Regression and Random Forest accuracy at all three stages](./model-accuracy.svg)

Pre-match predictions are only modestly more accurate than the Blue-side baseline: Logistic Regression reaches 54.9% accuracy and Random Forest 54.8%. At 10 minutes, Random Forest reaches 70.0% accuracy versus 69.8% for Logistic Regression. At 15 minutes, Logistic Regression reaches 74.0% versus 73.6% for Random Forest. Both models improve as early-game information becomes available, which is consistent with the added statistics describing the state of the match.

Random Forest has lower log loss and Brier score before the match and at 10 minutes; Logistic Regression is slightly better on both probability metrics at 15 minutes. These values alone do not prove that either model’s probabilities are well calibrated. Logistic Regression has higher Blue-win recall at both in-game stages, while Random Forest has higher accuracy and balanced accuracy at 10 minutes. No algorithm is the best on every metric and stage.

## Discussion and Limitations

The results support the project’s main question: draft information has some predictive value, but it is limited in this dataset; early-game statistics provide substantially more predictive information. For a draft-only estimate, Logistic Regression is marginally more accurate. Random Forest is marginally more accurate at 10 minutes, while Logistic Regression is marginally more accurate at 15 minutes. The 2025 files roughly doubled the available matches, but the larger dataset did not make pre-match accuracy high; the extra year also adds variation the models must handle.

These are preliminary results, not evidence that the models will achieve the same performance on future matches. The holdout is random rather than chronological, so matches from the same patches and competitive environment can appear in both training and test sets. The models may therefore perform worse on future patches or leagues. The first-blood timestamp limitation described above is also accepted: it may make snapshot evaluation optimistic, and the available data do not let us measure how often this happens.

Future work could (1) evaluate chronologically, such as training on earlier dates and testing on later matches or a later patch; (2) compare calibrated probabilities; (3) test additional features such as pick order, lane matchups, and patch; and (4) if event-timestamp data becomes available, verify first-blood availability or compare against a model that omits that feature. These steps would make the comparison more informative and better reflect use on unseen matches.

## Conclusion

This project combines 2025–2026 champion drafts with early-game team statistics to estimate League of Legends match outcomes. On a stratified random holdout, the draft-only models reached 54.8–54.9% accuracy, slightly above the 53.4% Blue-side baseline. The 10-minute models reached 69.8–70.0%, and the 15-minute models reached 73.6–74.0%. Neither algorithm dominates at every stage. The first-blood timestamp caveat and non-chronological split limit how confidently these results can be generalized to live predictions and future matches.

## Acknowledgment

I, Angel Antonio Villar Nolasco, aknowledge that AI assistance (GitHub Copilot in VS Code) was used to support software development, organize analysis, and help draft and revise this report. Additionally, ChatGPT was used to reformat the report draft.

## Source Code

**Public GitHub repository:** https://github.com/avillarn-cmyk/League-Of-Legends-Match-Outcome-Prediction-Algorithm

## Works Cited

ChainCC. “Free Data.” *ChainCC*, https://chaincc.lol/free/data. Accessed 2 Dec. 2026.

dem0nking. “League of Legends Champions Dataset.” *Kaggle*, https://www.kaggle.com/datasets/dem0nking/league-of-legends-champions-dataset. Accessed 2 Dec. 2026.

Karyekar, Sai. “League of Legends Match Outcome Prediction.” *GitHub*, https://github.com/saikaryekar/lol-match-prediction. Accessed 2 Dec. 2026.

Minhat. “LoL Match Prediction.” *GitHub*, https://github.com/minihat/LoL-Match-Prediction. Accessed 2 Dec. 2026.

Riot Games. “How to Play League of Legends.” *League of Legends*, https://www.leagueoflegends.com/en-us/how-to-play/. Accessed 2 Dec. 2026.

Scikit-learn Developers. “DictVectorizer.” *scikit-learn*, https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.DictVectorizer.html. Accessed 2 Dec. 2026.

Scikit-learn Developers. “Ensembles: Gradient Boosting, Random Forests, Bagging, Voting, Stacking.” *scikit-learn*, https://scikit-learn.org/stable/modules/ensemble.html#forest. Accessed 2 Dec. 2026.

Scikit-learn Developers. “Logistic Regression.” *scikit-learn*, https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression. Accessed 2 Dec. 2026.

Silva Junior, Jailson Barros da, and Claudio Campelo. “League of Legends Match Data at Various Time Intervals.” *Zenodo*, version 1, 31 Aug. 2023, https://doi.org/10.5281/zenodo.8303397. Accessed 2 Dec. 2026.
