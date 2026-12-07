# Caltech101 Stage 2 分群方法分析

**Stage 2 的整體首選是共享 κ vMF。** 它在 135／135 組用到全部 31 群且收斂，cosine silhouette 為 0.0863，在完整群覆蓋的設定中最高。若首要目標是在完整群覆蓋下提高右移一致率，Euclidean K-means 在表中的中位數略高（64.45% 對 64.04%）。

## 核心比較

每個 stage 使用三個獨立訓練 checkpoint、五個分群 seed、九個位置和同一批 512 張驗證圖。前三項指標先在各 checkpoint 取五個分群 seed 的中位數，再取跨 checkpoint 中位數。最後一欄直接計數用到全部 31 群的位置擬合。以下列出四種基線和討論所需的 FCM 設定。

| 方法 | 非空群中位數 | Cosine silhouette | 右移 8 px 一致率 | 用到 31 群 |
|---|---:|---:|---:|---:|
| Euclidean K-means | 31 | 0.0789 | 64.45% | 135／135 |
| Spherical K-means | 31 | 0.0816 | 63.61% | 135／135 |
| Diagonal GMM | 31 | 0.0537 | 61.15% | 135／135 |
| 共享 κ vMF | 31 | 0.0863 | 64.04% | 135／135 |
| Cosine FCM，m=1.10 | 31 | 0.0789 | 63.28% | 135／135 |
| Cosine FCM，m=1.25 | 11 | 0.0530 | 72.76% | 0／135 |
| Euclidean FCM 原始特徵，m=2.00 | 2 | 0.1633 | 88.17% | 0／135 |
| Euclidean FCM L2 特徵，m=2.00 | 2 | 0.1105 | 87.87% | 0／135 |

## 群分離和右移穩定性的取捨

共享 κ vMF 的 silhouette 在三個 checkpoint 的中位數介於 0.0842–0.0865，都高於同 checkpoint 的 Euclidean K-means。逐組配對，vMF 的 silhouette 贏 14／15 組，中位差為 +0.0057。兩者的右移一致率在逐組配對時互有勝負，vMF 減 K-means 的中位差為 +0.11 個百分點，範圍為 [−1.52, +2.02] 個百分點。K-means 的 64.45% 是各方法分別聚合後的結果。整體首選以群分離度為優先。

## Stage 2 需要把 m 降到 1.10 才能用足 31 群

m=1.25 時，三種 FCM 的非空群中位數只有 10–11，沒有任何一組用到全部群。m=2.00 時中位數進一步降至 2，三種方法皆在 135／135 組出現近重合中心。原始特徵的 Euclidean FCM 此時雖有 0.1633 silhouette 和 88.17% 右移一致率，兩個分數都反映少數群的表現。m=1.10 時，三種 FCM 全數用到 31 群且沒有近重合中心。若需要 fuzzy membership，cosine FCM 在這三組中 silhouette 最高（0.0789），右移一致率為 63.28%，59／135 組在迭代上限內收斂。

[完整 Stage 2 比較與實驗設定](../runs/analysis/clustering_robustness_20261206/REPORT.md#三個-checkpoint-比較)
