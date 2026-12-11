"""Ad content matrix (ads x content features) for content-based scoring."""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.preprocessing import normalize


def onehot(col, ignore=None):
    codes, uniques = pd.factorize(col)
    keep = np.ones(len(col), bool) if ignore is None else (col.to_numpy() != ignore)
    rows = np.arange(len(col))[keep]
    return sp.csr_matrix((np.ones(keep.sum()), (rows, codes[keep])),
                         shape=(len(col), len(uniques)))


def build_item_matrix(train_path="data/processed/train.parquet"):
    d = pd.read_parquet(train_path, columns=["adgroup_id", "cate_id", "brand", "price"])
    ads = d.drop_duplicates("adgroup_id").reset_index(drop=True)
    ads["price_tier"] = pd.qcut(ads.price, 4, labels=False, duplicates="drop")
    X = sp.hstack([onehot(ads.cate_id),
                   0.5 * onehot(ads.brand, ignore=0),
                   0.25 * onehot(ads.price_tier)]).tocsr()
    return ads[["adgroup_id"]], normalize(X)


if __name__ == "__main__":
    ads, X = build_item_matrix()
    sp.save_npz("data/processed/content_matrix.npz", X)
    ads.to_parquet("data/processed/content_matrix_ads.parquet", index=False)
    print("content matrix:", X.shape)