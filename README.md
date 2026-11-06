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

# Task II - Estimating Service Metrics from Device Statistics

1. **Model Training:** Train three models $M_1, M_2, M_3$ based on the data $Z = (X', Y)$ using the methods linear regression, random forest regression, and neural network regression. Train and test your models $M_i$ with the *validation-set technique*: you split the set of observations into two parts, the *training set* for computing the model $M_i$ and the *test set* for evaluating the accuracy of $M_i$. From the complete set of observations, you select uniformly at random 70% of the observations to form the training set and then assign the remaining 30% to the test set.

2. **Model Accuracy:** Compute the *estimation error* of the models $M_i$ on the test set. We define the estimation error as the $\text{Normalized Mean Absolute Error } (NMAE) = \frac{1}{\bar{y}} \left( \frac{1}{m} \sum_{j=1}^{m} |y_j - \hat{y}_j| \right)$, whereby $\hat{y}_j$ is the model estimation for the measured service metric $y_j$, and $\bar{y}$ is the average of the observations $y_j$ of the test set. Note that $\hat{y}_j = M_i(x_j)$.

3. **Model Evaluation:** Provide this evaluation of accuracy for all three methods. For neural network regression, describe how you perform a hyperparameter search and identify effective hyperparameters that give the best accuracy for your trace.

4. As a baseline for $M_i$, use a naïve method which relies on $Y$ values only. For each $x$ in the test set, it predicts a constant value $\bar{y}_{tr}$ which is the mean of the samples $y_j$ in the training set. Apply the naïve method and compute the NMAE for the test set.

5. **Time series plot:** Choose one method (either linear regression, random forest, or neural network) and produce a time series plot that shows both the measurements and the model estimations for the target on the test set. Show also the prediction of the naïve method (see Figure 1). For this plot choose a time interval with 1 000 samples of the test set and sort the samples according to time stamps.

6. Produce a density plot and a histogram for the target values on the test set. Set the bin size of the histogram to 1 frame for Video Frame Rate or 1 ms for Response Time.

7. Produce a density plot of the estimation errors $y_j - \hat{y}_j$ from the test set evaluation for all models $M_1, M_2, M_3$ on the same figure.

8. Based on the above results, figures, and graphs, discuss and compare the accuracy and computational overhead of estimating the target metric for the regression methods you used. You can measure the computational overhead as the training time of the model.

9. Optional

10. **Engineering perspective:** Give a use case where you would use a linear model for prediction and a use case where you would choose a random forest model. Explain your choices.