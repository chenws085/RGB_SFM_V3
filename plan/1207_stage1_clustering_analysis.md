# Caltech101 Stage 1 分群方法分析

**Stage 1 的整體首選是共享 κ vMF。** 在 135／135 組都用到 31 群的設定中，它的 silhouette（0.1149）與右移一致率（60.13%）都最高，且所有擬合都收斂。

## 核心比較

每個 stage 使用三個獨立訓練 checkpoint、五個分群 seed、九個位置和同一批 512 張驗證圖。前三項指標先在各 checkpoint 取五個分群 seed 的中位數，再取跨 checkpoint 中位數。最後一欄直接計數用到全部 31 群的位置擬合。以下列出四種基線和討論所需的 FCM 設定。

| 方法 | 非空群中位數 | Cosine silhouette | 右移 8 px 一致率 | 用到 31 群 |
|---|---:|---:|---:|---:|
| Euclidean K-means | 31 | 0.1116 | 59.07% | 134／135 |
| Spherical K-means | 31 | 0.1113 | 59.72% | 135／135 |
| Diagonal GMM | 31 | 0.0681 | 59.68% | 135／135 |
| 共享 κ vMF | 31 | 0.1149 | 60.13% | 135／135 |
| Cosine FCM，m=1.10 | 31 | 0.1114 | 59.59% | 135／135 |
| Cosine FCM，m=1.25 | 31 | 0.0896 | 60.42% | 130／135 |
| Cosine FCM，m=2.00 | 2 | 0.2317 | 90.34% | 0／135 |
| Euclidean FCM 原始特徵，m=2.00 | 2 | 0.2088 | 91.10% | 0／135 |

## 共享 κ vMF 的優勢有多大

同一 checkpoint 和分群 seed 下，共享 κ vMF 的 silhouette 在 15／15 組高於 Spherical K-means，配對中位差為 +0.0048，範圍為 [+0.0004, +0.0106]。對 Euclidean K-means 則贏 13／15 組。vMF 對 Spherical K-means 的右移一致率配對中位差為 +0.46 個百分點，範圍為 [−0.50, +1.80] 個百分點。這個 stage 的首選主要由群分離與完整群覆蓋支持。

## FCM 的高分出現在只剩兩群時

三種 FCM 在 m=2.00 時的非空群中位數均為 2，135／135 組都有近重合中心。此時 cosine FCM 的 silhouette 達 0.2317，而原始特徵 Euclidean FCM 的右移一致率達 91.10%。這些分數來自粗得多的分群。m=1.25 時，三種 FCM 的非空群中位數都回到 31，但完整群覆蓋只有 111–130／135 組，silhouette 也低於各自的 m=1.10。若需要 fuzzy membership，cosine FCM（m=1.10）在 135／135 組用到全部群，silhouette 0.1114、右移一致率 59.59%，75／135 組在上限內收斂。

[完整 Stage 1 比較與實驗設定](../runs/analysis/clustering_robustness_20261206/REPORT.md#三個-checkpoint-比較)
