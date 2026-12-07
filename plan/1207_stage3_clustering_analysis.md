# Caltech101 Stage 3 分群方法分析

**Stage 3 的整體首選是 Euclidean K-means。** 若目標是維持 31 群、群分離度高，並兼顧右移 8 px 的穩定性，它的 cosine silhouette 在 16 個設定中最高（0.2538），135 組擬合全部用到 31 群，右移一致率為 67.86%。若下游需要 fuzzy membership，三種 FCM 中以 **cosine FCM，m=1.10** 最合適。它同樣在 135 組擬合用到全部 31 群，silhouette 為 0.2457，右移一致率為 67.84%。

## 核心比較

Stage 3 使用三個獨立訓練 checkpoint、每個 checkpoint 五個分群 seed、九個位置，以及相同的 512 張驗證圖。下表分數先取每個 checkpoint 內五個 seed 的中位數，再取三個 checkpoint 的中位數。最右欄直接計數 135 組位置擬合中，驗證圖曾把全部 31 群選為 Top-1 的組數。

| 方法 | 非空群中位數 | Cosine silhouette | 右移 8 px 一致率 | 用到 31 群 |
|---|---:|---:|---:|---:|
| Euclidean K-means | 31 | **0.2538** | 67.86% | **135／135** |
| Spherical K-means | 31 | 0.2338 | 67.80% | 134／135 |
| Diagonal GMM | 31 | 0.1210 | 61.74% | 126／135 |
| 共享 κ vMF | 31 | 0.2446 | **68.14%** | 133／135 |
| Cosine FCM，m=1.10 | 31 | 0.2457 | 67.84% | **135／135** |
| Euclidean FCM 原始特徵，m=1.10 | 25 | 0.0456 | 63.22% | 10／135 |
| Euclidean FCM L2 特徵，m=1.10 | 23 | 0.1993 | 70.57% | 11／135 |
| Euclidean FCM L2 特徵，m=2.00 | 7 | 0.0746 | **79.04%** | 0／135 |

## 為什麼選 Euclidean K-means

Euclidean K-means 在三個 checkpoint 的 silhouette 中位數分別為 0.2562、0.2538 和 0.2531，三者都高於同 checkpoint 的共享 κ vMF 與 cosine FCM（m=1.10）。按同一 checkpoint 與分群 seed 配對，K-means 的 silhouette 對這兩個方法各贏 11／15 組，配對中位差分別為 +0.0097 和 +0.0082。K-means 的結果也較少隨 checkpoint 變動，三個 checkpoint 的 silhouette 中位數範圍為 0.2531–0.2562，共享 κ vMF 為 0.2174–0.2523，cosine FCM 為 0.2142–0.2476。個別配對有反轉，因此這個排序適用於本次整體比較。

共享 κ vMF 在非空群中位數同為 31 的方法中，右移一致率最高。它相對 K-means 的配對中位優勢是 **0.24 個百分點**，15 組配對差的範圍為 **−0.72 到 +1.84 個百分點**。如果下游以跨位置維持同一群為首要目標，vMF 可以列為候選。在本次設定下，這個小幅差距不足以取代 K-means 在 silhouette 和群覆蓋上的優勢。

## 如何解讀 FCM

如果只按右移一致率排名，最高的是 L2 Euclidean FCM（m=2.00）的 79.04%。它的非空群中位數只有 7，135 組擬合全都出現近重合中心。當許多中心重合，只剩少數群實際接收樣本時，右移前後較容易得到同一群。這個 79.04% 因此反映的是較粗的分群粒度。

若需要 soft membership，cosine FCM（m=1.10）保有完整群覆蓋，兩項分數也接近 K-means。它有 98／135 組在迭代上限內收斂，K-means 則是 135／135。現有比較衡量的是群覆蓋、分離度和右移 Top-1 一致率。Soft membership 的下游效用需要用對應任務的表現評估。

[完整 Stage 3 比較與實驗設定](../runs/analysis/clustering_robustness_20261206/REPORT.md#三個-checkpoint-比較)
