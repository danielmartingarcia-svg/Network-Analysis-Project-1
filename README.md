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

### Task II: Estimating Service Metrics from Device Statistics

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

### Task III: Studying the Impact of Data Pre-processing and Outlier Removal on the Prediction Accuracy

1. In Task I, you performed six different forms of pre-processing on the collected device measurements X. Together with the unprocessed measurements, you have seven different design matrices $X_{0},...,X_{6}$.


2. Perform a comparative study to find out which of the pre-processing methods performs best in terms of prediction accuracy. Study this issue for linear regression and random forest regression. Which pre-processing method works well for both regression methods?


3. (Optional) In Step 2, use LASSO or ridge regression and compare the results with those from linear regression. Do you observe any difference? Explain why differences might occur.


4. Detect and remove outliers. Take the design matrix $X_{5}$, whose feature columns are standardized. We call a sample an outlier when one of its components has an absolute value larger than a given threshold T. Plot the number of outliers of your data set in function of T within the range. The idea is that once the threshold T is decided, all samples with components whose absolute values are larger than T are removed from the data set.


5. Investigate the prediction error of a regressor in function of T for your data set. Start with the initial data set $S=X_{5}$ (the design matrix whose feature columns are standardized) and produce reduced data sets $S_{1},...,S_{10}$ for $T=10,20,30,...100$. For each $S_{i}$ use linear regression and random forest regression and evaluate the learned models. Assess the effect of outlier removal for both methods by producing a plot that shows the error (NMAE) in function of T.


6. (Optional) Investigate the distribution of the prediction error. In step 5, use 10-fold cross-validation. Present the results in a plot that shows the mean of 10 values and the 95% confidence interval in function of T.


7. Engineering perspective: Which considerations influence the choice of the threshold T for the use case of this project: estimating service metrics from device measurements?


### TASK IV: Predicting the Distribution of Target Variables using Histograms

1. Use data set $X_5$ and $Y$. Remove outliers for a threshold that keeps 98% of the samples in the data set.

2. The basic idea of this task is to discretize the target space $Y$ and use a histogram estimator for predicting $P(Y|X)$. This means that each $x \in X$ is mapped onto a histogram on $Y$.

3. In the case of $Y$ representing the Video Frame Rate, the $y$ values are integers, e.g., 15 Frames/sec. Consider the histogram on the interval $y \in [0.5, 30.5]$ with a bin size of 1. This results in 30 bins, with midpoints $1, 2, .., 30$.

4. In the case of $Y$ representing the Response Time, consider the histogram on the interval $y \in [y_{min}, y_{max}]$ whereby $y_{min}$ is the minimum $y$ value in the training set and $y_{max}$ is the maximum $y$ value. Divide this interval into 25 bins of equal size.

5. Consider each bin of the histogram as a separate class and use a random forest classifier to predict the probability for each class. The predicted value is computed as the expectation based on the probability over the midpoint of each bin.

6. To evaluate the accuracy of the method, compute the error of the predicted values with respect to the measured values over the test set. Express the error as $NMAE$. Compare the result with those from Tasks II and III.

7. For illustration purposes, choose two $x$ samples from the test set and draw the two predicted histograms. For both histograms, indicate the measured $y$ values, and describe how you compute the $25^{th}$, $50^{th}$, and $95^{th}$ percentile values.

8. Consider the $x$ samples in your data set that belong to the first hour (3600 seconds) of the experiment. Produce a time series plot that shows the predicted $25^{th}$, $50^{th}$, and $95^{th}$ percentile values of the target $Y$, together with the measured values.

9. To evaluate the accuracy of the predicted percentile values, you compute $\frac{1}{n} \sum_{t=1}^{n} \mathbb{1}\{y^{(t)} \leq a_{perc}(x^{(t)})\}$, for $perc = 0.25, 0.5,$ and $0.95$ on the above samples. In the formula, $(y^{(t)}, x^{(t)}), t = 1...n$ are the samples of the test set. $a_{perc}(x^{(t)})$ is the predicted percentile value for $x^{(t)}$. You can obtain this value from the predicted histogram for $x^{(t)}$. $\mathbb{1}\{Q\}$ denotes the indicator function, which takes the value $1$ if $Q$ is true, and the value $0$ otherwise. The summation is over the test set. The formula is a consistent estimator of the true coverage $perc$ of the quantile predictor on the test distribution.