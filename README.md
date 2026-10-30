# Network Analysis
## Project 1: Estimating Service Metrics from Device Measurements
In this project, you train regression models that map IT and network infrastructure measurements X to
predictions of service-level metrics Y . The measurements are obtained from a Video-on-Demand (VoD)
service and a Key-Value store (KV) service, and the service-level metrics are Video Frame Rate and Response
Time experienced by clients.

### Task 1: Data Exploration and Pre-processing
1. You receive a trace with data $X_0$ and $Y$. Describe the design matrix $X_0$ in terms of the number of sample rows and the number of feature columns. For the target values $Y$, compute the mean, standard deviation, maximum, minimum, 25th percentile, 50th percentile, and 95th percentile. Further, provide the density plot and histogram plot of $Y$ in a single figure.

2. Pre-process the data $X_0$ using the three methods below. Perform these methods on the feature columns as well as on the sample rows. This step produces six design matrices $X_1, X_2, ..., X_6$ in the form of NumPy arrays.

    (a) $l^2$ Linear normalization: linearly scale the values of each feature column so that its $l^2$-norm becomes 1 This produces the design matrix $X_1$. Then, linearly scale the values of each sample row so that its $l^2$-norm becomes 1 This produces $X_2$.

    (b) Restriction to interval: linearly map the values of each feature column of $X_0$ so that all lie within the interval [0,1]. This produces $X_3$. Then, perform this operation on each sample row, which gives $X_4$.

    (c) Standardization: map the values of each feature column linearly so that they have 0 mean and a variance of 1. This produces $X_5$. Then, perform this operation on each sample row, which gives $X_6$.

3. Reduce the design matrix $X_0$ as follows. Use a tree-based method to select the top 20 features, which produces the design matrix $X'$. Now using $X'$ and $Y$, create the new matrix $Z = (X',Y)$ through horizontal concatenation. Create a correlation matrix of $Z$, which is a square matrix whose cells (i,j) show the correlation value between feature column i and feature column j. Plot a heatmap of the correlation matrix. Describe and comment on your observations of this heatmap plot. **You will use the reduced matrix $X'$ in Task II.**

4. From the above heatmap, choose two features, one with the highest correlation (close to 1 or -1) with the target and one with the lowest correlation (close to 0). We call the feature with the highest correlation $F_h$ and the feature with the lowest correlation $F_l$. Plot the joint distribution of $F_h$ and the target $Y$ and the joint distribution of $F_l$ and the target $Y$. Compare these distribution plots and explain your observations. (To produce a joint distribution density plot, use the seaborn library and set the "kind" parameter to "hex" or "kde".)