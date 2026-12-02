# K-Means Clustering

[中文讲解](../06-K-means聚类.md)

![Official cover](../assets/k-means-clustering/cover.png)

Discover natural groups inside completely unlabeled data using Lloyd's two-step loop, the Elbow Method, Silhouette Score, and K-Means++.

An interactive visual guide to K-Means Unsupervised Clustering. Step through Lloyd's Assign-and-Move algorithm watching WCSS Inertia drop, pick the right K with a synced Elbow Curve and Silhouette Score, compare bad random starts against K-Means++, and see when to switch to DBSCAN or Gaussian Mixture Models.

You open a city grocery delivery startup with 5,000 customer addresses and budget for 4 dispatch hubs. Nobody hands you neighborhood labels: K-Means automatically slides those 4 hubs straight into the natural centers of demand.

## Learning Objectives

- Trace Lloyd's iterative two-step loop (assign points to nearest centroid, move each centroid to its cluster mean) and explain why WCSS Inertia drops monotonically until convergence.
- Combine an Elbow Curve (WCSS vs. K) with the Silhouette Score to select a meaningful cluster count K rather than blindly minimizing inertia.
- Diagnose why unlucky random centroid starts get stuck in poor local minima and explain how K-Means++ (D(x)^2 seeding) fixes initialization reliably.
- Identify K-Means geometric assumptions (equal spherical clusters + scaled features) and choose DBSCAN or Gaussian Mixture Models (GMM) when shapes are curved or elliptical.

## K-Means Clustering Explained Visually

- K-Means is Unsupervised Learning: with zero labels, it repeats two tiny steps (Assign points to nearest hub, Move hubs to group mean) until clusters stop shifting.
- Because WCSS Inertia always drops toward 0 as K grows, combine the Elbow Curve bend with the peak Silhouette Score to choose a sensible K.
- K-Means++ fixes bad random starts by spreading initial centroids far apart proportional to squared distance D(x)², escaping poor local minima reliably.
- Always scale features before K-Means, and switch to DBSCAN (curved rings/outliers) or Gaussian Mixture Models (stretched ellipses) when clusters are not round blobs.

Suppose a grocery delivery startup hands you 32 customer addresses plotted on a city map and asks: *"Where should we build 4 local dispatch hubs so vans drive the shortest total distance?"*

Notice there are **no right-answer labels** anywhere in the table (welcome to **Unsupervised Learning**!). **K-Means Clustering** solves this puzzle through an extraordinarily simple two-step dance called **Lloyd's Algorithm**:

1. **Assign:** Every customer pin locks onto whichever hub is closest.
2. **Move:** Each hub slides to the exact center of gravity (average X, average Y) of its assigned customers.

Click **Next Step** below to watch 4 hubs dropped near the middle of the city glide straight into the 4 real neighborhoods while **WCSS Inertia** (total squared van distance) plummets!

![KMeansStepperLab](../assets/k-means-clustering/lab-1.png)

<details>
<summary>Experiment panel text and additional views</summary>

**Initial view**

```text
INTERACTIVE LAB 1: STEP THROUGH LLOYD'S K-MEANS LOOP (ASSIGN → MOVE → REPEAT)
WCSS Inertia: Unassigned
1
2
3
4
Step 0: Drop Random Hubs · Numbered circles = K = 4 Delivery Hub Centroids
← Previous Step
Next Step →
Step 1 of 4

Zero labels exist! We drop 4 starting delivery hub pins near the middle of the city. Every customer address is still unassigned grey.
```

![Next Step 2/4](../assets/k-means-clustering/lab-1-state-01.png)

**Next Step 2/4**

```text
INTERACTIVE LAB 1: STEP THROUGH LLOYD'S K-MEANS LOOP (ASSIGN → MOVE → REPEAT)
WCSS Inertia: 27,752
1
2
3
4
Round 1A: Assign Nearest Hub · Numbered circles = K = 4 Delivery Hub Centroids
← Previous Step
Next Step →
Step 2 of 4

Every customer address locks onto whichever hub is physically closest (Euclidean distance). WCSS Inertia = 27752.
```

![Next Step 3/4](../assets/k-means-clustering/lab-1-state-02.png)

**Next Step 3/4**

```text
INTERACTIVE LAB 1: STEP THROUGH LLOYD'S K-MEANS LOOP (ASSIGN → MOVE → REPEAT)
WCSS Inertia: 2,588
1
2
3
4
Round 1B: Move Hubs to Mean · Numbered circles = K = 4 Delivery Hub Centroids
← Previous Step
Next Step →
Step 3 of 4

Each hub glides to the exact centre of gravity (average X, average Y) of its assigned customers, slashing WCSS Inertia down to 2588!
```

![Next Step 4/4](../assets/k-means-clustering/lab-1-state-03.png)

**Next Step 4/4**

```text
INTERACTIVE LAB 1: STEP THROUGH LLOYD'S K-MEANS LOOP (ASSIGN → MOVE → REPEAT)
WCSS Inertia: 2,588
1
2
3
4
Round 2A: Assign Nearest Hub · Numbered circles = K = 4 Delivery Hub Centroids
← Previous Step
Restart Loop
Step 4 of 4

Converged! Zero customers switched hubs, so Lloyd's Algorithm halts cleanly at WCSS = 2588!
```

</details>


[Open the original interactive lab](https://seeingml.com/learn/k-means-clustering/#lloyd-stepper)

Notice something clean: every single Assign step and Move step is guaranteed to lower (or keep equal) total WCSS Inertia, so K-Means ALWAYS converges in just a handful of rounds!

---

## How do you pick K? (Elbow Method + Silhouette Score)

Wait: in the real world, nobody tells you up front whether your city has `3`, `4`, or `7` customer segments!

You might think: *"Just pick whichever `K` gives the lowest WCSS Inertia!"* Careful: putting a dedicated delivery hub inside every single customer's living room (`K = 32`) gives **zero Inertia**, which is completely useless!

Slide **K from 1 to 8** below to watch two diagnostics work together: the **Elbow Curve** bends sharply right at `K = 4`, AND the **Silhouette Score** peaks cleanly at `K = 4`!

![ElbowMethodLab](../assets/k-means-clustering/lab-2.png)

<details>
<summary>Experiment panel text and additional views</summary>

**Initial view**

```text
INTERACTIVE LAB 2: CHOOSING K WITH THE ELBOW CURVE & SILHOUETTE SCORE
K = 4 · Silhouette: 0.75
City Clusters (K = 4)
Elbow (K = 4)
1
2
3
4
5
6
7
8
Elbow Curve: WCSS Inertia vs. K
Number of Clusters (K = 1 to 8)
K = 4 · WCSS = 2,588

K = 4 (Exact Elbow & Peak Silhouette = 0.75!): adding a 4th hub slashes Inertia dramatically, while adding a 5th barely helps at all. Both the Elbow Curve and Silhouette Score agree cleanly!
```

![Slider 1 = 1](../assets/k-means-clustering/lab-2-state-01.png)

**Slider 1 = 1**

```text
INTERACTIVE LAB 2: CHOOSING K WITH THE ELBOW CURVE & SILHOUETTE SCORE
K = 1 · Silhouette: N/A
City Clusters (K = 1)
Elbow (K = 4)
1
2
3
4
5
6
7
8
Elbow Curve: WCSS Inertia vs. K
Number of Clusters (K = 1 to 8)
K = 1 · WCSS = 52,123

K = 1 (Too Few Clusters): notice how one hub gets stretched awkwardly across two distinct neighborhoods, leaving WCSS Inertia high (52,123).
```

![Slider 1 = 8](../assets/k-means-clustering/lab-2-state-02.png)

**Slider 1 = 8**

```text
INTERACTIVE LAB 2: CHOOSING K WITH THE ELBOW CURVE & SILHOUETTE SCORE
K = 8 · Silhouette: 0.31
City Clusters (K = 8)
Elbow (K = 4)
1
2
3
4
5
6
7
8
Elbow Curve: WCSS Inertia vs. K
Number of Clusters (K = 1 to 8)
K = 8 · WCSS = 1,340

K = 8 (Over-Splitting): Inertia ALWAYS shrinks as K grows (reaching 0 at K = 32), yet Silhouette drops to 0.31 because you are slicing natural neighbourhoods arbitrarily in half!
```

</details>


[Open the original interactive lab](https://seeingml.com/learn/k-means-clustering/#elbow-silhouette)

---

## Escaping the bad start trap: K-Means++

Lloyd's algorithm always walks downhill, yet it is only guaranteed to reach a **local minimum**, not the global best clustering!

If two randomly dropped hubs accidentally land inside the same top-left neighborhood, they split one cluster needlessly in half while another hub stays stuck forever straddling two distant neighborhoods. Toggle between **Unlucky Random Start** and **K-Means++** below to see why scikit-learn enables `init="k-means++"` by default!

![InitTrapLab](../assets/k-means-clustering/lab-3.png)

<details>
<summary>Experiment panel text and additional views</summary>

**Initial view**

```text
INTERACTIVE LAB 3: THE RANDOM START TRAP VS. K-MEANS++ SMART SPREAD
Unlucky Random Start
K-Means++ (Default)
1
2
3
4
Converged Final Inertia (WCSS): 14,217 · Silhouette: 0.46

Stuck in a bad local minimum (WCSS = 14,217)! Because Hubs 1 and 2 happened to drop inside the top-left neighborhood, they split ONE group needlessly in half while Hub 4 stays trapped straddling two distant right-side neighborhoods forever.
```

![K-Means++ (Default)](../assets/k-means-clustering/lab-3-state-01.png)

**K-Means++ (Default)**

```text
INTERACTIVE LAB 3: THE RANDOM START TRAP VS. K-MEANS++ SMART SPREAD
Unlucky Random Start
K-Means++ (Default)
1
2
3
4
Converged Final Inertia (WCSS): 2,588 · Silhouette: 0.75

Global optimum unlocked (WCSS = 2,588, Silhouette = 0.75)! K-Means++ picks the first hub randomly, then chooses every subsequent starting hub with probability proportional to squared distance D(x)² from existing hubs, spreading them cleanly apart.
```

</details>


[Open the original interactive lab](https://seeingml.com/learn/k-means-clustering/#kmeans-plusplus)

---

## When K-Means breaks (and what to pick instead)

Because K-Means measures plain Euclidean distance to a single round center point, it implicitly assumes every real group is a **compact, roughly spherical blob of similar size**.

Click through the three geometries below to see where K-Means shines and where you should immediately switch to **DBSCAN** or **Gaussian Mixture Models (GMM)**!

![WhenKMeansBreaksLab](../assets/k-means-clustering/lab-4.png)

<details>
<summary>Experiment panel text and additional views</summary>

**Initial view**

```text
INTERACTIVE LAB 4: WHEN K-MEANS BREAKS (AND WHAT TO PICK INSTEAD)
1. Round Blobs
2. Concentric Rings
3. Stretched Ribbons
Dashed line = K-Means straight Euclidean Voronoi cut (Colour = K-Means assigned cluster)

K-Means Shines!: Equal-sized, roughly spherical (round) clusters are K-Means heaven. Straight perpendicular Voronoi fences divide the two neighborhoods cleanly and run fast even on millions of rows.
```

![2. Concentric Rings](../assets/k-means-clustering/lab-4-state-01.png)

**2. Concentric Rings**

```text
INTERACTIVE LAB 4: WHEN K-MEANS BREAKS (AND WHAT TO PICK INSTEAD)
1. Round Blobs
2. Concentric Rings
3. Stretched Ribbons
Dashed line = K-Means straight Euclidean Voronoi cut (Colour = K-Means assigned cluster)

K-Means Fails! Switch to DBSCAN: Because K-Means only draws straight perpendicular Voronoi boundaries between centroids, it chops concentric rings straight down the middle like a pizza! Density-based DBSCAN traces arbitrary curves and rings effortlessly.
```

![3. Stretched Ribbons](../assets/k-means-clustering/lab-4-state-02.png)

**3. Stretched Ribbons**

```text
INTERACTIVE LAB 4: WHEN K-MEANS BREAKS (AND WHAT TO PICK INSTEAD)
1. Round Blobs
2. Concentric Rings
3. Stretched Ribbons
Dashed line = K-Means straight Euclidean Voronoi cut (Colour = K-Means assigned cluster)

K-Means Fails! Switch to GMM: K-Means assumes every cluster is an equal-radius circle around its mean. Faced with two long stretched diagonal ribbons, it cuts straight across both instead of along them! Gaussian Mixture Models (GMM) learn stretched elliptical covariances cleanly.
```

</details>


[Open the original interactive lab](https://seeingml.com/learn/k-means-clustering/#when-kmeans-breaks)

Just like [KNN](../../来源.md#doc-16-07) and [SVMs](../../来源.md#doc-16-08), never forget to put `StandardScaler()` ahead of `KMeans()` whenever columns use different measurement units!

### See the WCSS Objective, K-Means++ D² Seeding & Silhouette Coefficient

  **1. Within-Cluster Sum of Squares (WCSS / Inertia):** Given unlabeled observations $\mathbf{x}_1, \dots, \mathbf{x}_n \in \mathbb{R}^d$, K-Means partitions indices into $K$ disjoint clusters $C_1, \dots, C_K$ with centroids $\boldsymbol{\mu}_k$ minimizing total squared Euclidean distortion:

$$
\min_{\{C_k\}, \{\boldsymbol{\mu}_k\}} \sum_{k=1}^{K} \sum_{\mathbf{x}_i \in C_k} \|\mathbf{x}_i - \boldsymbol{\mu}_k\|_2^2
$$

  Finding the global optimum is NP-hard even for $K = 2$ in general dimensions (Aloise et al., 2009). **Lloyd's algorithm** (Lloyd, 1982) performs alternating coordinate descent: fixing $\boldsymbol{\mu}_k$ minimizes the objective via nearest-centroid Voronoi cells, while fixing $C_k$ minimizes each quadratic sum uniquely at the sample mean $\boldsymbol{\mu}_k = \frac{1}{|C_k|}\sum_{\mathbf{x}_i \in C_k}\mathbf{x}_i$.

  **2. K-Means++ Approximation Guarantee (Arthur & Vassilvitskii, 2007):** Sampling the first seed uniformly and each subsequent seed $\mathbf{x}$ with probability proportional to $D(\mathbf{x})^2 / \sum_{\mathbf{z}} D(\mathbf{z})^2$ (where $D(\mathbf{x})$ is the shortest distance to any already-chosen center) guarantees an expected objective within $\mathcal{O}(\log K)$ of the true global optimum before Lloyd's iterations even start!

  **3. Silhouette Coefficient (Rousseeuw, 1987):** For each observation $i$, let $a(i)$ be its mean distance to other points in its own cluster and $b(i)$ be its smallest mean distance to any other cluster:

$$
s(i) = \frac{b(i) - a(i)}{\max\!\big(a(i),\, b(i)\big)} \in [-1, +1]
$$

  Values near $+1$ indicate crisp, well-separated clusters; values near $0$ indicate overlapping borders; negative values signal misassigned points.

### See StandardScaler + K-Means++ & Silhouette Selection in Python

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

---

---

**Congratulations: you just completed Path 03!**

Across **Core ML Models**, you mastered all six classical workhorses of applied machine learning: **K-Nearest Neighbors**, **Decision Trees**, **Random Forests**, **Gradient Boosting (XGBoost / LightGBM / CatBoost)**, **Support Vector Machines**, and **K-Means Clustering**.

Ready to step from classical algorithms into Deep Learning? Continue straight into [Path 04: Neural Networks & the Perceptron](../../来源.md#doc-16-09) or browse the complete [Visual Library](../../来源.md#doc-16-10).

## Quick Intuition Check

Four quick real-world scenarios. No scores, just test your intuition.

### 1. Why can you NOT choose the best number of clusters K simply by picking whichever K produces the lowest WCSS Inertia?

- A. Because WCSS Inertia always drops monotonically toward 0 as K increases (reaching 0 when every single point is its own cluster)
- B. Because WCSS Inertia always increases with larger K
- C. Because K-Means only works for K = 2
- D. Because Inertia requires supervised ground-truth labels y

**Answer: A.** Adding more centroids always shrinks distances to the nearest center. Instead of minimizing raw Inertia, look for the diminishing-returns Elbow bend and verify with peak Silhouette Score.

### 2. How does K-Means++ improve over plain random centroid initialization?

- A. It chooses each new initial centroid with probability proportional to squared distance D(x)² from existing seeds, spreading them across separate clusters
- B. It automatically chooses the optimal value of K without user input
- C. It eliminates the need for feature scaling
- D. It turns K-Means into a supervised classifier

**Answer: A.** Spreading initial seeds far apart via D(x)² probability avoids dropping multiple seeds into the same cluster and prevents Lloyd's loop from getting trapped in high-Inertia local minima.

### 3. Your unlabeled sensor points form two clean concentric rings (an inner circle surrounded by an outer halo). K-Means slices straight down the middle of both rings. Which clustering algorithm fits this geometry naturally?

- A. DBSCAN (density-based clustering that follows arbitrary curved shapes and rings without assuming round centroids)
- B. K-Means with 500 more Lloyd iterations
- C. Plain Linear Regression
- D. Increasing K to 20

**Answer: A.** K-Means always divides space with straight Euclidean Voronoi boundaries between centroids. DBSCAN connects dense neighboring regions, tracing rings and crescents effortlessly.

### 4. Because K-Means measures Euclidean distance from every point to each centroid, forgetting to run StandardScaler on mixed-unit columns (like Annual Spend in £ vs. Visits per Month) lets the larger-unit column dominate clustering.

- A. True
- B. False

**Answer: A.** True! Just like KNN and SVM, always standardize features before K-Means so every column contributes fairly to cluster distances.

## Frequently Asked Questions

### How does K-Means clustering work step by step?

First, place K starting cluster centers (centroids) using K-Means++. Then repeat two steps until nothing changes: (1) assign every unlabeled data point to its closest centroid, and (2) move each centroid to the average coordinates (mean) of the points currently assigned to it.

### How do you choose the right number of clusters (K) in K-Means?

Run K-Means across several candidate values of K and inspect two diagnostics together: the Elbow Curve (look for the bend where WCSS Inertia stops dropping sharply) and the Silhouette Score (choose the K that maximizes cohesion within clusters relative to separation from neighboring clusters).

### What is K-Means++ and why is it the default in scikit-learn?

Standard random starts can drop two initial centroids into the same cluster and trap Lloyd's algorithm in a bad local minimum forever. K-Means++ spreads initial centroids far apart by choosing each new seed with probability proportional to squared distance D(x)^2 from existing centroids.

### Do you need to scale features before running K-Means?

Yes! Because K-Means assigns points using Euclidean distance, a column measured in thousands (such as annual spend in pounds) will completely dominate a small-scale column (such as website visits) unless you run StandardScaler first.

### When should you use DBSCAN or GMM instead of K-Means?

Use K-Means for fast segmentation of compact, roughly spherical clusters when you know roughly how many groups you want. Switch to DBSCAN for curved shapes, concentric rings, or heavy outlier noise, and switch to Gaussian Mixture Models (GMM) for stretched elliptical clusters of unequal sizes.
