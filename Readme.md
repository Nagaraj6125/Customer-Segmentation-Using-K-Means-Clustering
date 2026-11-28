# Customer Segmentation Using K-Means Clustering

## Project Overview

This project implements an unsupervised machine learning approach to segment mall customers based on their annual income and spending behaviour using the **K-Means Clustering algorithm**.

The objective is to identify distinct customer groups and generate meaningful business insights that can help shopping malls improve their marketing strategies, customer engagement, and customer retention.

Unlike supervised learning, K-Means does not require predefined target labels. It discovers patterns and groups customers based on similarities in their feature values.



## Problem Statement

Understanding customer behaviour is essential for businesses to develop effective marketing strategies.

However, treating all customers in the same way may lead to ineffective marketing campaigns.

This project addresses the problem by grouping customers into meaningful segments based on:

- Annual Income
- Spending Score

These segments can help businesses understand customer purchasing patterns and develop targeted marketing strategies.



## Dataset Information

**Dataset:** Mall Customer Segmentation Dataset

**Source:** [Kaggle – Customer Segmentation Tutorial](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python)

**File:** `Mall_Customers.csv`

**Dataset dimensions:**
- Total records: 200 customers
- Total columns: 5



### Dataset Features

| Feature | Description |
|---|---|
| CustomerID | Unique customer identifier |
| Gender | Customer gender |
| Age | Customer age |
| Annual Income (k$) | Annual income in thousands of dollars |
| Spending Score (1-100) | Score assigned based on customer spending behaviour |



## Technologies and Libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook / VS Code



## Project Workflow

### 1. Data Loading and Exploration

Loaded the dataset using Pandas and performed initial data exploration.

Operations performed:
- Displayed the first few records using `head()`.
- Checked dataset dimensions using `shape`.
- Inspected column names and data types.
- Checked missing values.
- Generated descriptive statistics using `describe()`.
- Checked duplicate records.

**Finding:** The dataset contains 200 records, with no missing values or duplicate records.



### 2. Exploratory Data Analysis (EDA)

Performed exploratory data analysis to understand the distribution and relationships between customer features.

Visualizations created:

- Annual Income Distribution – Understanding the distribution of customer income.
- Spending Score Distribution – Understanding customer spending patterns.
- Income vs Spending Score Scatter Plot – Exploring possible customer groupings.

These visualizations helped identify patterns in customer behaviour before applying clustering.



### 3. Feature Selection

Selected the following two features for clustering:

- Annual Income (k$)
- Spending Score (1-100)

```python
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]
```

CustomerID was excluded because it is only an identifier. Gender and Age were not included in this initial clustering experiment.



### 4. Feature Scaling

Applied StandardScaler to standardize the selected features.

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)
```

**Why scaling?**

K-Means is a distance-based algorithm. Features with larger numerical ranges can dominate distance calculations.

StandardScaler transforms features to approximately:
- Mean = 0
- Standard Deviation = 1

This ensures that both selected features contribute more fairly to clustering.



### 5. Finding the Optimal Number of Clusters

Used two evaluation techniques to select the number of clusters.

**A. Elbow Method**

The Elbow Method uses Within-Cluster Sum of Squares (WCSS), also called inertia, to measure the compactness of clusters.

Tested different values of K from 1 to 10.

The resulting graph showed a bend around K = 5, suggesting five clusters as a reasonable choice.

**B. Silhouette Score**

The Silhouette Score measures how well-separated the resulting clusters are.

The score ranges from -1 to +1.

- Close to +1: Well-separated clusters.
- Around 0: Overlapping clusters.
- Negative values: Some data points may be assigned to inappropriate clusters.

Compared different values of K.

| Number of Clusters (K) | Silhouette Score |
|---|---:|
| 2 | 0.3213 |
| 3 | 0.4666 |
| 4 | 0.4939 |
| 5 | **0.5547** |
| 6 | 0.5399 |
| 7 | 0.5281 |
| 8 | 0.4552 |
| 9 | 0.4571 |
| 10 | 0.4432 |

**Result:** K = 5 achieved the highest Silhouette Score among the tested values.

Both the Elbow Method and Silhouette Score supported selecting five clusters.



### 6. Model Training

Implemented the K-Means algorithm using Scikit-learn.

```python
from sklearn.cluster import KMeans

kmeans = KMeans(
    n_clusters=5,
    init='k-means++',
    n_init=10,
    random_state=42
)

labels = kmeans.fit_predict(X_scaled)
```

**Parameter explanation:**

- `n_clusters=5`: Creates five clusters.
- `init='k-means++'`: Uses an improved centroid initialization strategy.
- `n_init=10`: Runs the algorithm with 10 different centroid initializations and retains the best result.
- `random_state=42`: Ensures reproducibility.

The model assigned each customer to one of five clusters, represented by labels 0 to 4.



### 7. Cluster Visualization

Visualized the clustering results using a scatter plot.

- X-axis: Annual Income
- Y-axis: Spending Score
- Different colours: Different customer clusters.

The visualization helped identify five distinct customer groups based on their income and spending behaviour.


### 8. Centroid Visualization

Extracted the cluster centroids from the trained model.

```python
centroids = scaler.inverse_transform(
    kmeans.cluster_centers_
)
```

The inverse transformation converts centroid coordinates back to the original feature scale.

Displayed the centroids on the scatter plot using red X markers.

These points represent the centre of each cluster.



### 9. Cluster Distribution

Counted the number of customers assigned to each cluster.

```python
df['Cluster'] = labels

print(
    df['Cluster'].value_counts().sort_index()
)
```

The model generated five customer groups with different customer counts.

A cluster distribution chart was also used to visualize the number of customers in each group.


### 10. Cluster Interpretation and Business Insights

Calculated the average Annual Income and Spending Score for each cluster to understand the characteristics of the customer groups.

Based on these characteristics, the five segments can be interpreted as:

| Customer Segment | Characteristics | Business Strategy |
|---|---|---|
| High Income + High Spending | Premium customers | VIP memberships and exclusive rewards |
| High Income + Low Spending | Customers with lower spending activity | Personalized offers and premium promotions |
| Low Income + High Spending | Customers with active spending behaviour | Loyalty points and repeat-purchase rewards |
| Low Income + Low Spending | Budget-conscious customers | Affordable products and discounts |
| Medium Income + Medium Spending | Average customers | Seasonal offers and product recommendations |

These recommendations help businesses create targeted marketing campaigns instead of treating all customers identically.

*Note: Actual cluster IDs are arbitrary. The segment descriptions should be mapped to the corresponding cluster IDs using the calculated cluster averages.*


## Model Evaluation

The Silhouette Score was used to evaluate the clustering quality.

**Final selected configuration:**
- Algorithm: K-Means
- Number of clusters: 5
- Silhouette Score: 0.5547

The model produced reasonably well-separated customer groups on the selected features.

This score is a clustering evaluation metric, not classification accuracy.


## Key Learnings

Through this project, I gained practical experience with:

- Understanding unsupervised machine learning.
- Performing exploratory data analysis.
- Selecting relevant features.
- Applying feature scaling using StandardScaler.
- Understanding the K-Means clustering algorithm.
- Selecting K using the Elbow Method.
- Evaluating clustering using the Silhouette Score.
- Understanding centroids and cluster assignments.
- Visualizing customer segments.
- Converting machine learning results into business insights.



## Future Improvements and Development Roadmap

The current implementation focuses on developing and evaluating the machine learning model. The following stages are planned to turn it into a complete, deployable application.


### Phase 1: Model Improvement

- Experiment with additional features such as Age and Gender.
- Compare clustering results using different feature combinations.
- Test different clustering algorithms such as DBSCAN and Hierarchical Clustering.
- Evaluate cluster stability and business usefulness.


### Phase 2: Model Saving and Serialization

Save the trained model and preprocessing object so they can be reused without retraining every time.

Planned tools:
- Joblib
- Scikit-learn

Expected artifacts:
- `kmeans_model.pkl`
- `scaler.pkl`


### Phase 3: Backend Development

Develop a backend API to connect the trained machine learning model with an application.

Planned technology:
- Python
- FastAPI
- REST APIs

Expected functionality:
- Accept customer information through API requests.
- Apply the saved scaler to incoming data.
- Predict the customer's cluster.
- Return the cluster assignment and segment information as a response.


### Phase 4: Frontend Development

Develop a simple user interface where users can enter customer information and view the predicted customer segment.

Possible technologies:
- HTML
- CSS
- JavaScript
- React (optional)

Expected functionality:
- Customer data input.
- Customer segment prediction.
- Cluster visualization.
- Display of business recommendations.


### Phase 5: Database Integration

Integrate a database to store customer information and prediction history.

Planned technology:
- Supabase / PostgreSQL

Expected functionality:
- Store customer records.
- Save predicted cluster assignments.
- Retrieve previous predictions.
- Maintain customer segmentation history.


### Phase 6: Model Deployment

Deploy the backend and frontend so the application can be accessed online.

Possible platforms:
- Render
- Railway
- Vercel

The deployed application will allow users to interact with the customer segmentation model through a web interface.


### Phase 7: Monitoring and Maintenance

- Monitor API performance.
- Track prediction requests.
- Monitor changes in customer data distributions.
- Retrain the model when necessary.
- Evaluate whether the customer segments remain useful over time.


## Expected Final Application

The long-term goal is to build a complete Customer Segmentation Application with the following architecture:

```text
             User
              |
              v
       Frontend Interface
              |
              v
         FastAPI Backend
              |
              v
      Input Data Preprocessing
              |
              v
       Saved K-Means Model
              |
              v
      Predicted Customer Cluster
              |
              v
      Business Recommendations
              |
              v
       Supabase / PostgreSQL
```

## Project Status

**Completed:**
- Dataset loading and exploration
- Exploratory Data Analysis
- Feature selection
- Feature scaling
- Elbow Method
- Silhouette Score comparison
- K-Means model training
- Cluster visualization
- Centroid visualization
- Cluster distribution analysis
- Cluster interpretation
- Business recommendations

**Planned:**
- Model serialization
- Model improvement
- FastAPI backend development
- Frontend development
- Database integration
- Application deployment
- Model monitoring and maintenance

## Final Conclusion

This project demonstrates how unsupervised machine learning can be used to understand customer behaviour and identify meaningful customer segments.

By implementing K-Means clustering, five customer groups were identified using Annual Income and Spending Score.

The Elbow Method and Silhouette Score helped select K = 5, achieving a Silhouette Score of 0.5547.

The project currently covers the machine learning development and evaluation stages. Future development will focus on integrating the model with a backend, frontend, and database to create a complete customer segmentation application.

---

**Author:** Nagaraj P.  
**Domain:** Artificial Intelligence and Machine Learning  
**Project Type:** Unsupervised Machine Learning  
**Algorithm:** K-Means Clustering