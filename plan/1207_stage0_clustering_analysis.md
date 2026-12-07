# Caltech101 Stage 0 分群方法分析

**Stage 0 的整體首選是共享 κ vMF。** 它的 cosine silhouette 在 16 個設定中最高（0.2670），135／135 組用到全部 31 群且收斂，右移一致率為 90.86%。若優先看完整群覆蓋下的右移一致率，Spherical K-means 略高，為 90.97%。

## 核心比較

每個 stage 使用三個獨立訓練 checkpoint、五個分群 seed、九個位置和同一批 512 張驗證圖。前三項指標先在各 checkpoint 取五個分群 seed 的中位數，再取跨 checkpoint 中位數。最後一欄直接計數用到全部 31 群的位置擬合。以下列出四種基線和討論所需的 FCM 設定。

| 方法 | 非空群中位數 | Cosine silhouette | 右移 8 px 一致率 | 用到 31 群 |
|---|---:|---:|---:|---:|
| Euclidean K-means | 31 | 0.2624 | 90.78% | 135／135 |
| Spherical K-means | 31 | 0.2640 | 90.97% | 135／135 |
| Diagonal GMM | 31 | 0.1928 | 90.41% | 135／135 |
| 共享 κ vMF | 31 | 0.2670 | 90.86% | 135／135 |
| Cosine FCM，m=1.10 | 31 | 0.2653 | 90.82% | 135／135 |
| Euclidean FCM L2 特徵，m=1.10 | 31 | 0.2651 | 90.86% | 135／135 |
| Euclidean FCM 原始特徵，m=2.00 | 31 | 0.0657 | 92.14% | 75／135 |
| Euclidean FCM L2 特徵，m=2.00 | 30 | 0.0849 | 93.08% | 65／135 |

## 共享 κ vMF 的優勢有多大

共享 κ vMF 對 Spherical K-means 的 silhouette 在 15 組 checkpoint × 分群 seed 配對中贏 14 組，中位差為 +0.0044，範圍為 [−0.0061, +0.0251]。對 Euclidean K-means 贏 11 組，中位差為 +0.0022。群分離有小幅優勢，右移一致率則接近。表中的 90.86% 與 90.97% 各自跨 checkpoint 聚合，直接相減和逐組配對估計回答的問題不同。逐組配對的右移差（vMF 減 Spherical K-means）中位數為 +0.11 個百分點。

## FCM 的高一致率伴隨較弱的分離

L2 Euclidean FCM（m=2.00）的右移一致率達 93.08%，silhouette 只有 0.0849，135 組中只有 65 組用到全部群，且 79 組至少有一對近重合中心。原始特徵的 Euclidean FCM（m=2.00）即使非空群中位數為 31，也只有 75／135 組用到全部群。若需要 fuzzy membership，cosine FCM（m=1.10）有完整群覆蓋，silhouette 為 0.2653，右移一致率為 90.82%，91／135 組在迭代上限內收斂。

[完整 Stage 0 比較與實驗設定](../runs/analysis/clustering_robustness_20261206/REPORT.md#三個-checkpoint-比較)
