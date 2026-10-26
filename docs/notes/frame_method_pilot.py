"""Pilot of frame signatures x scoring methods (2026-10-27); see frame_method_pilot.md.

Reads the old program's scores of the Cook et al. articles from NewsBiasDetectionProgramBackup
(read-only). Run from the VM: $HOME/fvenv/bin/python docs/notes/frame_method_pilot.py
"""
import os
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

warnings.filterwarnings("ignore")
base = os.environ.get("BACKUP", os.path.expanduser("~/mnt/NewsBiasDetectionProgramBackup"))
X = np.load(base + "/output_framing/03_score/names_replaced/bias.npy").astype(float)
docs = pd.read_csv(base + "/output_framing/03_score/names_replaced/docs.csv", encoding="utf-8-sig")
lab = (pd.read_csv(base + "/framing/chinese_news_framing_dataset.csv")
       .drop_duplicates("web_link").set_index("web_link")["frames"])
fr = sorted({f for s in lab.dropna() for f in s.split(",")})
keep = docs.doc_id.isin(lab.index).values
X = X[keep]
L = lab.loc[docs.doc_id[keep]].fillna("")
Y = np.array([[f in s.split(",") for f in fr] for s in L]).astype(int)
K = len(fr)


def signatures(Z, Y, kind):
    out = []
    for k in range(K):
        if kind == "mean":
            out.append(Z[Y[:, k] == 1].mean(0) - Z[Y[:, k] == 0].mean(0))
        elif kind == "lda":
            out.append(LDA(solver="lsqr", shrinkage="auto").fit(Z, Y[:, k]).coef_[0])
        else:
            out.append(LogisticRegression(C=0.05, max_iter=2000).fit(Z, Y[:, k]).coef_[0])
    S = np.array(out)
    return S / np.linalg.norm(S, axis=1, keepdims=True)


kinds, modes = ["mean", "lda", "logistic"], ["separate", "joint", "joint_nonneg"]
A = {(s, m): [] for s in kinds for m in modes}
R2 = {s: [] for s in kinds}
COS = {s: [] for s in kinds}
for rep in range(5):
    P = {key: np.zeros(Y.shape) for key in A}
    for tr, te in KFold(5, shuffle=True, random_state=rep).split(X):
        mu, sd = X[tr].mean(0), X[tr].std(0)
        Ztr, Zte = (X[tr] - mu) / sd, (X[te] - mu) / sd
        for s in kinds:
            S = signatures(Ztr, Y[tr], s)
            if rep == 0:
                C = S @ S.T
                COS[s].append(np.median(np.abs(C[~np.eye(K, dtype=bool)])))
            P[(s, "separate")][te] = Zte @ S.T
            P[(s, "joint")][te] = np.linalg.lstsq(S.T, Zte.T, rcond=None)[0].T
            for a, t in zip(te, Zte):
                w, _ = nnls(S.T, t)
                P[(s, "joint_nonneg")][a] = w
                if rep == 0:
                    R2[s].append(1 - np.sum((t - S.T @ w) ** 2) / np.sum(t ** 2))
    for key in A:
        A[key].append([roc_auc_score(Y[:, k], P[key][:, k]) for k in range(K)])

print("Average AUC over frames")
print(pd.DataFrame([[np.mean(A[(s, m)]) for m in modes] for s in kinds],
                   index=kinds, columns=modes).round(3).to_string())
print("\nAUC per frame")
print(pd.DataFrame({f"{s}/{m}": np.mean(A[(s, m)], 0) for s in kinds for m in modes},
                   index=fr).round(3).to_string())
for s in kinds:
    print(f"{s}: signature overlap (median |cos|) {np.mean(COS[s]):.2f}; "
          f"joint, weights >= 0, explains {np.median(R2[s]):.2f}")
