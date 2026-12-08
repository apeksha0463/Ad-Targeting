"""All team-adjustable choices live here."""
REPO_ID = "reczoo/TaobaoAd_x1"
ZIP_NAME = "TaobaoAd_x1.zip"
MD5 = {"train.csv": "eaabfc8629f23519b04593e26c7522fc",
       "test.csv": "f5ae6197e52385496d46e2867c1c8da1"}

USER_FRACTION = 0.05      # share of users kept
SEED = 42
VALID_FRACTION = 0.10     # random rows held out of train (no timestamps exist)
MAX_SEQ_LEN = 50

# ASSUMPTION: the dataset card lists ipv/cart/fav/buy but does not say which
# integer code is which. Confirm with your team before reporting results.
BTAG_WEIGHTS = {1: 0.1, 2: 0.5, 3: 0.3, 4: 1.0}

# fused score = CLICK*clk + CATE*category_affinity + BRAND*brand_affinity
FUSION_WEIGHTS = {"click": 0.7, "cate": 0.2, "brand": 0.1}
