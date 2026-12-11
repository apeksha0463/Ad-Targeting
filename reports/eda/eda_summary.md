
# Exploratory data analysis

Dataset: TaobaoAd_x1 (Alibaba display-ad click log, 2017-05-06 to 2017-05-13). All figures use the training split unless stated otherwise.


## 1. Overview

| split | rows | users | ads | click rate |
|---|---|---|---|---|
| train | 981,915 | 50,165 | 229,447 | 5.18% |
| valid | 108,743 | 28,600 | 61,763 | 5.17% |
| test | 153,900 | 18,413 | 70,297 | 5.15% |

The processed files have 27 columns: 21 original columns plus 6 added by our pipeline. The sample keeps all rows of a random 5% of users (seed 42). Train and validation come from days 1-7 and test is day 8.


## 2. Columns

| column | group | type | unique | range | meaning |
|---|---|---|---|---|---|
| row_id | Added | int64 | 981,915 | 0 to 981,914 | Row number, used in prediction files |
| clk | Label | int64 | 2 | 0 to 1 | 1 = the user clicked the ad, 0 = no click |
| btag_his | History | list of int | list | length 0-50 | Past behaviour types, oldest or newest first is not documented |
| cate_his | History | list of int | list | length 0-50 | Past categories the user interacted with (up to 50) |
| brand_his | History | list of int | list | length 0-50 | Past brands the user interacted with (up to 50) |
| userid | User | int64 | 50,165 | 36 to 1,141,722 | Anonymous user ID |
| cms_segid | User | int64 | 97 | 0 to 96 | Anonymous micro-group ID |
| cms_group_id | User | int64 | 13 | 0 to 12 | Anonymous group ID |
| final_gender_code | User | int64 | 2 | 1 to 2 | 1 = male, 2 = female |
| age_level | User | int64 | 7 | 0 to 6 | Age level (0-6) |
| pvalue_level | User | int64 | 4 | 0 to 3 | Consumption grade: 1 low, 2 mid, 3 high (0 = unknown) |
| shopping_level | User | int64 | 3 | 1 to 3 | Shopping depth: 1 shallow, 2 moderate, 3 deep |
| occupation | User | int64 | 2 | 0 to 1 | 1 = college student, 0 = not |
| new_user_class_level | User | int64 | 5 | 0 to 4 | City level (tier); the only location-like field |
| adgroup_id | Ad | int64 | 229,447 | 16 to 846,807 | Ad ID |
| cate_id | Ad | int64 | 4,733 | 1 to 12,960 | Product category ID |
| campaign_id | Ad | int64 | 164,714 | 3 to 423,435 | Campaign ID |
| customer | Ad | int64 | 113,087 | 1 to 255,863 | Advertiser ID |
| brand | Ad | int64 | 51,559 | 0 to 461,321 | Brand ID (0 = unknown or rare) |
| price | Ad | float64 | 4,589 | 0.0001 to 1 | Item price (scaled to 0-1 in this file) |
| pid | Context | int64 | 2 | 0 to 1 | Scenario / ad slot (two values) |
| btag | Context | int64 | 1 | 1 to 1 | Behaviour type of the record |
| hist_len | Added | int64 | 51 | 0 to 50 | Number of items in the user's history |
| cate_affinity | Added | float64 | 4,325 | 0 to 1 | Weighted share of history matching the ad's category (0-1) |
| brand_affinity | Added | float64 | 2,735 | 0 to 1 | Weighted share of history matching the ad's brand (0-1) |
| engagement_score | Added | float64 | 14,539 | 0 to 1 | 0.7*click + 0.2*cate_affinity + 0.1*brand_affinity |
| ad_text | Added | str | 198,692 | text | Template sentence describing the ad |


## 3. Data quality

| check | result |
|---|---|
| Missing values (any column) | 0 |
| Exact duplicate rows | 0 |
| Rows with empty history | 0.15% |
| Rows with unknown brand (brand = 0) | 30.7% |
| Rows with unknown city level (0) | 26.8% |

Empty histories are stored as empty lists, not blanks, so they are not counted as missing values. Brand 0 is the dataset's marker for an unknown or rare brand, and city level 0 most likely means unknown (the dataset page does not say).


## 4. Target: clicks

Only 5.18% of impressions are clicked, so the classes are heavily imbalanced. A model that never predicts a click is 94.8% accurate, which is why we report AUC and GAUC.

![Click versus no click in the training split](target.png)
*Click versus no click in the training split*


## 5. Users and region

Bars show the share of rows; the red line shows the click rate in each group.

![Gender, age level and consumption grade](users_a.png)
*Gender, age level and consumption grade*

![Shopping depth, occupation and city level](users_b.png)
*Shopping depth, occupation and city level*

Region: the data has no country, province or city column. The closest field is `new_user_class_level` (city level), with 5 values. `cms_segid` and `cms_group_id` are anonymous micro-groups, not places. All users are Taobao shoppers, so they are presumably in China, but the file does not say.

| new_user_class_level | rows | users | click_rate |
|---|---|---|---|
| 0 | 263231 | 16109 | 5.19% |
| 1 | 73163 | 3736 | 5.25% |
| 2 | 314008 | 15349 | 5.19% |
| 3 | 179149 | 8237 | 5.15% |
| 4 | 152364 | 6734 | 5.1% |

Users: 50,165. Female share 64.7%, college students 5.6%. Rows per user: median 6, max 1964.


## 6. Ads

229,447 distinct ads, 4,733 categories, 51,559 brands, 164,714 campaigns and 113,087 advertisers.

![Price, impressions per ad and exposure concentration](ads.png)
*Price, impressions per ad and exposure concentration*

The top 1% of ads receive 21.7% of all impressions; the median ad has 2 impressions. This long tail is the popularity-bias problem discussed in the Day 6 assignment.

Ten most-shown categories:

| cate_id | impressions | click_rate |
|---|---|---|
| 6261 | 110866 | 6.11% |
| 1665 | 55662 | 5.67% |
| 4520 | 40680 | 4.82% |
| 4282 | 36541 | 5.4% |
| 4281 | 35908 | 5.91% |
| 6426 | 28649 | 5.17% |
| 4284 | 20993 | 5.37% |
| 4280 | 18260 | 5.47% |
| 4283 | 17373 | 5.28% |
| 6423 | 17008 | 4.96% |

![Click rate by price tier and by whether the brand is known](ads_ctr.png)
*Click rate by price tier and by whether the brand is known*


## 7. Behaviour history and engineered features

![History length, behaviour codes and click rate by history length](history.png)
*History length, behaviour codes and click rate by history length*

Median history length is 50 (cap 50). Behaviour code shares: 1 = 91.8%, 2 = 3.9%, 3 = 2.1%, 4 = 2.2%. The dataset page does not say which code is view, cart, favourite or buy, so the weights in config.py are an assumption.

![Distributions of the engineered affinity and engagement scores](scores.png)
*Distributions of the engineered affinity and engagement scores*

Average history match by outcome (a higher value for clicks means the history carries signal):

| outcome | cate_affinity | brand_affinity |
|---|---|---|
| no click | 0.0918 | 0.0093 |
| click | 0.1116 | 0.0119 |


## 8. Time

The source logs have a Unix timestamp for every impression (for example 1494032110 = 2017-05-06 08:55:10 Beijing time), covering 2017-05-06 to 2017-05-13. The TaobaoAd_x1 file does not include that column. The only time information is the split: days 1-7 are train and validation, day 8 is test. Validation is a random 10% of days 1-7, not a later time block.

| split | click rate | mean history length |
|---|---|---|
| train | 5.18% | 48.6 |
| valid | 5.17% | 48.6 |
| test | 5.15% | 49.0 |


## 9. Content-based matrix

Each ad is a sparse vector over content features (category, known brand, price tier). Matrix shape: 229,447 ads x 56,296 features, 625,097 non-zero entries (0.0048% filled). Rows are normalised to unit length, so a dot product between two ads is their cosine similarity.

![Sparsity of the content matrix](content_matrix.png)
*Sparsity of the content matrix*

The largest feature is shared by 58,646 ads and 28,205 features belong to a single ad. Ads with an unknown brand have one fewer feature than ads with a known brand.

Example: the five ads most similar to ad 117738 (first row is the ad itself):

| adgroup_id | cosine | cate_id | brand | price |
|---|---|---|---|---|
| 117738 | 1.000 | 333 | 259883 | 0.1689 |
| 713618 | 1.000 | 333 | 259883 | 0.1541 |
| 769410 | 0.900 | 333 | 0 | 0.2133 |
| 125136 | 0.900 | 333 | 0 | 0.1696 |
| 755538 | 0.900 | 333 | 0 | 0.1319 |
| 626608 | 0.900 | 333 | 0 | 0.1911 |

What it can and cannot do: the matrix describes ads only, so it works for a brand-new ad whose category, brand and price are known. It cannot tell apart ads that share category, brand and price tier, and it says nothing about users until it is combined with a user's history.


## 10. Key findings

- Clicks are rare (5.18%), so use ranking metrics, not accuracy.
- Exposure is concentrated: the top 1% of ads get 21.7% of impressions (Gini 0.62).
- 30.7% of rows have an unknown brand.
- There is no timestamp and no region column in this version of the data.
- The data is clean: no missing values and no duplicate rows were found.
