# K 均值聚类（K-Means Clustering）

## 算法介绍

**K 均值聚类把没有标签的数据分成 $K$ 组，让每组样本尽量靠近自己的质心。** 输入是数值特征与给定的簇数，输出是质心位置和每条样本的簇编号。编号只标识分组，业务含义要结合每组数据解释。

**拟合与分配新样本。** 先初始化 $K$ 个质心，再反复执行两个步骤。给定质心，把每个样本分到欧氏距离最近的簇；给定分组，把每个质心更新为该组样本的均值。两步都使簇内平方距离和不增。分组或质心变化足够小后停止。新样本可以分给最近的已拟合质心。

**手算一次。** 一维样本为 $0,2,8,10$，设 $K=2$，初始质心为 $0,8$。第一次分配得到 $\{0,2\}$ 和 $\{8,10\}$，质心更新为 $1,9$，簇内平方和从 $8$ 降到 $4$。下一次分配仍得到原来的两组，质心也就保持不变。

**什么时候用。** 当欧氏距离能表达相似度，且数据大致形成紧凑的团块时，K 均值简单且易于解释。混合量纲时先处理尺度，选择 $K$ 时结合业务需求、肘部法和轮廓系数。不同初始质心可能给出不同结果，可用 K-means++ 配合多次初始化。若是弯曲、嵌套或含大量噪声的簇，应比较其他聚类方法。

[返回专题目录](README.md)

![章节封面](assets/k-means-clustering/cover.png)

利用 Lloyd 算法在无标签样本中寻找分组，并比较肘部法、轮廓系数与 K-means++ 初始化。

## 1. 按最近中心分组，再移动中心

把 32 个顾客地址画在地图上，想设置 4 个配送站。数据没有正确分组标签，这是无监督学习示例。Lloyd 算法先把每个顾客分给最近站点，再把各站移到所服务顾客坐标的均值。点击下一步，观察分组、站点位置与簇内平方和。目标是欧氏距离的平方和，不直接等于实际路网里程。

![按最近中心分组，再移动中心的演示](assets/k-means-clustering/lab-1.png)

**逐步执行 Lloyd 算法。** 编号圆点是配送站质心，灰色顾客表示尚未分组。WCSS 是簇内平方距离和。 这里没有分组标签。先在城市中部放置 4 个初始配送站，灰色地址都还没分配。

按顺序观察初始化、样本归属与质心更新。

**实验状态 1：下一步 2/4**

![实验 1 状态 1](assets/k-means-clustering/lab-1-state-01.png)

按欧氏距离把每个地址分给最近的站点。这一轮的簇内平方距离和为 27,752。

**实验状态 2：下一步 3/4**

![实验 1 状态 2](assets/k-means-clustering/lab-1-state-02.png)

把每个配送站移到它所服务地址的坐标平均位置。中心移动后，簇内平方距离和降到 2,588。

**实验状态 3：下一步 4/4**

![实验 1 状态 3](assets/k-means-clustering/lab-1-state-03.png)

再次按最近站点分配，没有顾客改变归属，因此 Lloyd 算法结束。最终簇内平方距离和仍为 2,588。

[打开交互实验 1](https://seeingml.com/learn/k-means-clustering/#lloyd-stepper)

## 2. 怎样确定簇数

K 越大，理想最小簇内平方和不会增加。如果每人一个站，平方和直接变为零，仍无法给出有用分组。原实验扫过 K=1 至 8，示例中 K=4 附近有肘部，轮廓分数也在 K=4 表现最好。轮廓系数可用于比较至少两个有效簇的结果。

**读图｜肘部曲线与轮廓系数。** 左图是城市分组，肘部曲线横轴为簇数 K，纵轴为 WCSS。面板同时显示轮廓系数。

**K = 1**

![实验 2 状态 1](assets/k-means-clustering/lab-2-state-01.png)

K=1 时，一个站要同时服务不同街区，簇内平方和高达 52,123。单簇无法通过轮廓系数判断簇间分离程度。

**K = 4**

![怎样确定簇数的演示](assets/k-means-clustering/lab-2.png)

K=4 时出现明显肘点，轮廓系数达到 0.75。增加第 4 个站使簇内平方和明显下降，增加第 5 个站收益已很小。这个示例中两种判断方法指向同一个 K。

**K = 8**

![实验 2 状态 2](assets/k-means-clustering/lab-2-state-02.png)

K=8 将自然街区切得过细。增加 K 会让最优簇内平方和不增，单独给每个地址建站可把它降到零，但此处轮廓系数已下降到 0.31。

[打开交互实验 2](https://seeingml.com/learn/k-means-clustering/#elbow-silhouette)

## 3. 初始化陷阱与 K-means++

如果两个随机中心一开始落在同一片街区，算法可能把这片街区切开，同时合并其他区域。切换随机初始化与 K-means++，比较收敛结果。后者先均匀选第一个点，后续用到最近已有中心的距离平方确定抽样权重。它改善期望表现，不能保证每次找到全局最优。

![初始化陷阱与 K-means++的演示](assets/k-means-clustering/lab-3.png)

**随机初始化和 K-means++。** 图中数字标出质心。比较最终簇内平方距离和与轮廓系数。 两个初始质心落在同一个左上街区，把本来的一组分成两组。另一个质心却同时承担两个相距很远的右侧街区，迭代停在 WCSS 为 14,217 的局部结果。

对照随机初始中心与 K-means++ 的结果。

**实验状态 1：K-Means++ （默认）**

![实验 3 状态 1](assets/k-means-clustering/lab-3-state-01.png)

先随机选第一个中心，以后按到最近已选中心的距离平方分配抽样概率，让初始中心更分散。这个示例得到 WCSS 2,588、轮廓系数 0.75；不同数据上的单次结果仍可能受初始化影响。

[打开交互实验 3](https://seeingml.com/learn/k-means-clustering/#kmeans-plusplus)

## 4. 什么时候换一种聚类

比较圆形团块、同心环和拉长的椭圆。最近质心的分组倾向于形成紧凑簇。对弯曲形状和噪声点可考虑 DBSCAN，椭圆形分布可考虑高斯混合模型。混合单位可能让数值范围大的列支配欧氏距离，应按任务选择特征缩放。

![什么时候换一种聚类的演示](assets/k-means-clustering/lab-4.png)

**不同形状的聚类对照。** 虚线是 K-means 的欧氏 Voronoi 分界，颜色是模型给出的簇编号。 大小相近且近似球形的簇很适合 K-means。直线状的 Voronoi 分界在这里清楚地分开了两组样本。

切换团块、同心环和椭圆数据，对照聚类结果。

**实验状态 1：2. 同心环**

![实验 4 状态 1](assets/k-means-clustering/lab-4-state-01.png)

面对同心环，质心生成的直线分界把内圈和外环一起切成两半。基于密度的 DBSCAN 可以沿样本密集区域识别任意形状的环。

**实验状态 2：3. 拉长的带状簇**

![实验 4 状态 2](assets/k-means-clustering/lab-4-state-02.png)

两组细长斜带会被 K-means 的直线分界横着截断。高斯混合模型可为各组学习椭圆协方差，表达拉长、倾斜的形状。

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

运行前先准备训练数据，以及代码需要的验证集或测试集。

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

用下面四道题检查理解。

1. 为什么不能直接选择 WCSS 最低的 K？**簇数变大就能降低该值，极端情况下每个样本单独成簇**。
2. K-means++ 怎样改善初始化？**倾向于选取离已有中心较远的点**。
3. 两个同心环适合换什么算法？**可尝试 DBSCAN**。
4. 消费额和月访问数直接用欧氏距离，大数值范围的列可能主导分组。**对**。
