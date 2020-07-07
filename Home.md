**In this project, we will analyze the dataset which contains 492 frauds out of 284,807 transactions. Our objective of this project is to fit the dataset into our machine learning models (Random Forest classifiers, Logistic Regression, Decision Tree , and Naive Baye) in order to predict precisely while dealing with the highly unbalanced dataset.**

**Our next step is to deal with the unbalanced issue. We will use the over-sampling technique (SMOTE) to resample the dataset to make the numbers of frauds and normal transactions even.**

**The last step is to compare the machine learning methods and we found that Logistic Regression returned the highest AUC score.**

**Task 1)**

a) Apply Any classification of your choice (KNN, Naïve Bayes, SVM, Random Forest, ...) and report the performance

b) Visualize the number of samples per class (This is a binary classification, 0: Non-Fraud and 1: Fraud) and report your observation
**Code Explanation : **
Firstly, I have imported all the required libraries. 
![](https://github.com/HarikaGurram/CreditCardFrauddetection_ML_Project/blob/master/Screenshots/importinglibraries.PNG)

Loaded the dataset using pandas, The data is having 284807 rows and 30 columns.
The count of Normal transactions are 284315 and fraud transactions are 492 

![](https://github.com/HarikaGurram/CreditCardFrauddetection_ML_Project/blob/master/Screenshots/loadingdataset_FN.PNG)

Visualizing the number of normal transactions and fraud transactions in terms of Class 0 and 1

![](https://github.com/HarikaGurram/CreditCardFrauddetection_ML_Project/blob/master/Screenshots/fraudandNormalbefore.PNG) 

Standardizing Dataset which means scaling the data to have zero mean and unit variance.
 
![](https://github.com/HarikaGurram/CreditCardFrauddetection_ML_Project/blob/master/Screenshots/standardizingdata.PNG)

Partitioning dataset into train and test sets
 
![](https://github.com/HarikaGurram/CreditCardFrauddetection_ML_Project/blob/master/Screenshots/Trainandtest.PNG)

Training Datasets:
Four machine learning algorithms: Random Forest , Logistic Regression, Decision Tree and Naive Baye classifiers were trained using the processed data.
 
![](https://github.com/HarikaGurram/CreditCardFrauddetection_ML_Project/blob/master/Screenshots/TrainingmodelsbeforeSmote.PNG)

Printing out confusion matrix of all classifiers before sampling
 
![](https://github.com/HarikaGurram/CreditCardFrauddetection_ML_Project/blob/master/Screenshots/ConfusionmatrixbeforeSmote.PNG)

Heatmap of Confusion Matrix of all 4 Classifiers before sampling 
 
![](https://github.com/HarikaGurram/CreditCardFrauddetection_ML_Project/blob/master/Screenshots/CM_beforestand_1.PNG)

![](https://github.com/HarikaGurram/CreditCardFrauddetection_ML_Project/blob/master/Screenshots/CM_beforestand_2.PNG) 

Performing SMOTE Over Sampling: Training unbalanced dataset with algorithms may lead to misclassification of minority class. Therefore, to compensate for the unbalanced data, we will use SMOTE oversampling method to resample the dataset.  
Again, Training the models after Smote Over Sampling 

![](https://github.com/HarikaGurram/CreditCardFrauddetection_ML_Project/blob/master/Screenshots/SmoteOverSAmpling.PNG)

Printing out confusion matrix of all classifiers After sampling
 
 
![](https://github.com/HarikaGurram/CreditCardFrauddetection_ML_Project/blob/master/Screenshots/ConfusionmatrixAfterSmote.PNG)


Heatmap of Confusion Matrix of all 4 Classifiers After Over Sampling 
 
![](https://github.com/HarikaGurram/CreditCardFrauddetection_ML_Project/blob/master/Screenshots/CM_Afterstand_1.PNG)

![](https://github.com/HarikaGurram/CreditCardFrauddetection_ML_Project/blob/master/Screenshots/CM_Afterstand_2.PNG) 

Accuracy of all models:

![](https://github.com/Project1-MachineLearning/CreditCardFraudDetection/blob/master/Screenshots/AllAccuracy.PNG)


Classification Report of all four Classifiers

![](https://github.com/HarikaGurram/CreditCardFrauddetection_ML_Project/blob/master/Screenshots/AllCLassifiersClassificationReport.PNG)


Receiver Operating Characteristic of Random Forest Classifier

![](https://github.com/HarikaGurram/CreditCardFrauddetection_ML_Project/blob/master/Screenshots/ROC_RDF.PNG)
 
Receiver Operating Characteristic of Logistic Regression Classifier
 
![](https://github.com/HarikaGurram/CreditCardFrauddetection_ML_Project/blob/master/Screenshots/ROC_LRC.PNG)

Receiver Operating Characteristic of Decision Tree Classifier
 
![](https://github.com/HarikaGurram/CreditCardFrauddetection_ML_Project/blob/master/Screenshots/ROC_DTC.PNG)

Receiver Operating Characteristic of Naive Bayes Classifier 

![](https://github.com/HarikaGurram/CreditCardFrauddetection_ML_Project/blob/master/Screenshots/ROC_NBC.PNG)

**RESULT: As we can see that the accuracy of Logistic Regression Classifier is high compared to other 3 classifiers.**

**Task c) This dataset is unbalanced meaning we don’t have equal number of samples per class. Consequently, we need specific techniques when dealing with unbalanced dataset. Please study one of the techniquesor challenges we face while working on unbalanced datasetand discuss it shortly.**

**Solution :** As discussed earlier, an unbalanced dataset is one in which the target variable has more observations in one specific class than the others.
In order to overcome unbalanced data we need to perform under sampling or over sampling

**Under sampling:**
In this method basically we downsize the actual data set in such a way that the ratio of the dependent categories become 10:1. Some of the ways to do under sampling is :
a. Condensed Nearest-Neighbor
b. One-Sided Selection
As under sampling reduces the dataset, the model is more prone to error. So better we use Over Sampling.

**Over Sampling :**
This method increases the number of samples in the data set.
Increase the minority class so that the data set becomes balanced by creating synthetic observations based upon the existing minority observations.
Ways to perform Over sampling:

**SMOTE:** First it finds the n-nearest neighbors in the minority class for each of the samples in the class . Then it draws a line between the neighbors an generates random points on the lines.

**ADASYN:** Its a improved version of Smote. After creating those samples it adds a random small values to the points thus making it more realistic.
In the above program we have performed Smote oversampling as the dataset is unbalanced.
