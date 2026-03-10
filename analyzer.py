import pandas as pd

def analyze_dataset(df):

    report = {}

    # Basic info
    report["num_rows"] = df.shape[0]
    report["num_columns"] = df.shape[1]

    # Missing values
    missing = df.isnull().sum()
    report["missing_values"] = missing[missing > 0]

    # Duplicate rows
    report["duplicates"] = df.duplicated().sum()

    # Data types
    report["data_types"] = df.dtypes

    # Numeric and categorical columns
    report["numeric_columns"] = df.select_dtypes(include=['int64','float64']).columns.tolist()
    report["categorical_columns"] = df.select_dtypes(include=['object']).columns.tolist()

    # Correlation check
    if len(report["numeric_columns"]) > 1:
        corr = df[report["numeric_columns"]].corr()
        report["correlation_matrix"] = corr
    else:
        report["correlation_matrix"] = None

    return report

def generate_recommendations(df):

    suggestions = []

    # Missing values
    missing_percent = (df.isnull().sum() / len(df)) * 100

    for col, percent in missing_percent.items():

        if percent > 50:
            suggestions.append(f"Column '{col}' has more than 50% missing values. Consider dropping it.")

        elif percent > 0:
            suggestions.append(f"Column '{col}' has {percent:.1f}% missing values. Consider filling using mean/median or mode.")

    # Duplicate rows
    duplicates = df.duplicated().sum()

    if duplicates > 0:
        suggestions.append(f"{duplicates} duplicate rows found. Consider removing duplicates.")

    # Categorical columns
    cat_cols = df.select_dtypes(include=['object']).columns

    if len(cat_cols) > 0:
        suggestions.append("Categorical columns detected. Consider encoding them using Label Encoding or One-Hot Encoding.")

    # Numeric scaling
    num_cols = df.select_dtypes(include=['int64','float64']).columns

    if len(num_cols) > 0:
        suggestions.append("Numeric features detected. Consider scaling using StandardScaler or MinMaxScaler.")

    # Correlation check
    if len(num_cols) > 1:
        corr = df[num_cols].corr().abs()

        for i in range(len(corr.columns)):
            for j in range(i):
                if corr.iloc[i, j] > 0.9:
                    suggestions.append(
                        f"High correlation detected between '{corr.columns[i]}' and '{corr.columns[j]}'. Consider removing one."
                    )

    return suggestions

def dataset_quality_score(df):

    score = 100

    # missing values penalty
    missing_percent = df.isnull().sum().sum() / (df.shape[0] * df.shape[1])

    if missing_percent > 0.1:
        score -= 20
    elif missing_percent > 0.05:
        score -= 10

    # duplicates penalty
    duplicates = df.duplicated().sum()

    if duplicates > 0:
        score -= 10

    return max(score, 0)

def suggest_ml_models(df):

    suggestions = []

    target_col = df.columns[-1]   # assume last column is target

    if df[target_col].dtype == 'object' or df[target_col].nunique() < 10:
        problem_type = "Classification"

        models = {
            "Logistic Regression":
            """from sklearn.linear_model import LogisticRegression
model = LogisticRegression()
model.fit(X_train, y_train)""",

            "Random Forest Classifier":
            """from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier()
model.fit(X_train, y_train)""",

            "SVM":
            """from sklearn.svm import SVC
model = SVC()
model.fit(X_train, y_train)"""
        }

    else:
        problem_type = "Regression"

        models = {
            "Linear Regression":
            """from sklearn.linear_model import LinearRegression
model = LinearRegression()
model.fit(X_train, y_train)""",

            "Random Forest Regressor":
            """from sklearn.ensemble import RandomForestRegressor
model = RandomForestRegressor()
model.fit(X_train, y_train)""",

            "Gradient Boosting":
            """from sklearn.ensemble import GradientBoostingRegressor
model = GradientBoostingRegressor()
model.fit(X_train, y_train)"""
        }

    return problem_type, models

def preprocessing_code_suggestions():

    code = {

        "Handling Missing Values":
        """from sklearn.impute import SimpleImputer
imputer = SimpleImputer(strategy='mean')
X = imputer.fit_transform(X)""",

        "Encoding Categorical Features":
        """from sklearn.preprocessing import OneHotEncoder
encoder = OneHotEncoder()
X = encoder.fit_transform(X)""",

        "Feature Scaling":
        """from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X = scaler.fit_transform(X)""",

        "Train Test Split":
        """from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)"""
    }

    return code