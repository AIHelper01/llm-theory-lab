# K 均值聚类（K-Means Clustering）

来源：[SeeingML 原文](https://seeingml.com/learn/k-means-clustering/)。原作者 Muhammad Aashir Irshad / SeeingML。

本文为中文翻译与静态 Markdown 改编，按 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 分发。代码示例保留原变量和参数，采用 [MIT 许可](SEEINGML-LICENSE-CODE.txt)。

[返回专题目录](README.md) · [本地英文原文](原文/06-K-means聚类.md)

![SeeingML 原版封面](assets/k-means-clustering/cover.png)

## 1. 按最近中心分组，再移动中心

把 32 个顾客地址画在地图上，想设置 4 个配送站。数据没有正确分组标签，这是无监督学习示例。Lloyd 算法先把每个顾客分给最近站点，再把各站移到所服务顾客坐标的均值。点击下一步，观察分组、站点位置与簇内平方和。目标是欧氏距离的平方和，不直接等于实际路网里程。

![按最近中心分组，再移动中心的原站演示画面](assets/k-means-clustering/lab-1.png)

[打开交互实验 1](https://seeingml.com/learn/k-means-clustering/#lloyd-stepper)

## 2. 怎样确定簇数

K 越大，理想最小簇内平方和不会增加。如果每人一个站，平方和直接变为零，仍无法给出有用分组。原实验扫过 K=1 至 8，示例中 K=4 附近有肘部，轮廓分数也在 K=4 表现最好。轮廓系数可用于比较至少两个有效簇的结果。

![怎样确定簇数的原站演示画面](assets/k-means-clustering/lab-2.png)

[打开交互实验 2](https://seeingml.com/learn/k-means-clustering/#elbow-silhouette)

## 3. 初始化陷阱与 K-means++

如果两个随机中心一开始落在同一片街区，算法可能把这片街区切开，同时合并其他区域。切换随机初始化与 K-means++，比较收敛结果。后者先均匀选第一个点，后续用到最近已有中心的距离平方确定抽样权重。它改善期望表现，不能保证每次找到全局最优。

![初始化陷阱与 K-means++的原站演示画面](assets/k-means-clustering/lab-3.png)

[打开交互实验 3](https://seeingml.com/learn/k-means-clustering/#kmeans-plusplus)

## 4. 什么时候换一种聚类

比较圆形团块、同心环和拉长的椭圆。最近质心的分组倾向于形成紧凑簇。对弯曲形状和噪声点可考虑 DBSCAN，椭圆形分布可考虑高斯混合模型。混合单位可能让数值范围大的列支配欧氏距离，应按任务选择特征缩放。

![什么时候换一种聚类的原站演示画面](assets/k-means-clustering/lab-4.png)

[打开交互实验 4](https://seeingml.com/learn/k-means-clustering/#when-kmeans-breaks)

## 公式与推导

簇内平方和可分别对样本归属与中心坐标最小化，这正是 Lloyd 算法两步。一般高维下的全局优化是 NP 难问题。K-means++ 的距离平方播种有期望 O(log K) 近似保证。轮廓系数用样本在本簇内的平均距离 a 和到其他各簇的最小平均距离 b，计算 (b−a)/max(a,b)。

$$
\min_{\{C_k\}, \{\boldsymbol{\mu}_k\}} \sum_{k=1}^{K} \sum_{\mathbf{x}_i \in C_k} \|\mathbf{x}_i - \boldsymbol{\mu}_k\|_2^2
$$

$$
s(i) = \frac{b(i) - a(i)}{\max\!\big(a(i),\, b(i)\big)} \in [-1, +1]
$$

## Python 示例

示例沿用教程的变量名。运行前先准备代码中用到的训练数据及验证或测试数据。

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

X_scaled = StandardScaler().fit_transform(X)

# Sweep K and check both Inertia (Elbow) and Silhouette Score
for k in range(2, 8):
    km = KMeans(n_clusters=k, init="k-means++", n_init="auto", random_state=42)
    labels = km.fit_predict(X_scaled)
    sil = silhouette_score(X_scaled, labels)
    print(f"K={k} | Inertia={km.inertia_:8.1f} | Silhouette={sil:.3f}")
```

## 随堂练习

以下为原教程四道题的中文问答版。

1. 为什么不能直接选择 WCSS 最低的 K？**簇数变大就能降低该值，极端情况下每个样本单独成簇**。
2. K-means++ 怎样改善初始化？**倾向于选取离已有中心较远的点**。
3. 两个同心环适合换什么算法？**可尝试 DBSCAN**。
4. 消费额和月访问数直接用欧氏距离，大数值范围的列可能主导分组。**对**。
