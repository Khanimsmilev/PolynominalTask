import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Lasso, Ridge
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from matplotlib import pyplot as plt
from sklearn.pipeline import Pipeline

df = pd.read_excel('income_predictor_100.xlsx')
print(df.head())
X = df[["Age","EducationLevel","Experience_years","WeeklyHours","CityCostIndex"]]
# X = X.fillna(X.median(numeric_only=True)) #method 1 doldurmag ucun
y = df[["Income_AZN"]]
imputer = SimpleImputer(strategy='median')
X_imputed = imputer.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_imputed, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2= r2_score(y_test, y_pred)
#r2 0.71
print(f"r2 score {r2}\nmae {mae}\nmse {mse}")
scores=cross_val_score(model,X,y,cv=5,scoring="r2")
print("Every fold per score : ",scores)
print("Average R2",np.mean(scores))

#Polynominal

# poly = PolynomialFeatures(degree=3) #r2 menfi oldu (overfitting)
poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X_imputed)

X_train,X_test,y_train,y_test=train_test_split(X_poly,y,test_size=0.2,random_state=42)
poly_model = Pipeline([
    ("poly", PolynomialFeatures(degree=2)), #with pipeline
    ("scaler", StandardScaler()),
    ("linreg", LinearRegression())
    ])
# poly_model = LinearRegression()
poly_model.fit(X_train, y_train)

y_pred_poly = poly_model.predict(X_test)
r2_poly = r2_score(y_test, y_pred_poly)
#
scores=cross_val_score(poly_model,X_poly,y,cv=5,scoring="r2")
print("Every fold per score : ",scores)
print("Average R2",np.mean(scores))
print(f"R2 Score: {r2_poly}")
degrees = [1, 2, 3, 4, 5]
train_errors = []
test_errors = []

for d in degrees:
    model = Pipeline([
        ("poly", PolynomialFeatures(degree=d)),
        ("scaler", StandardScaler()),
        ("linreg", LinearRegression())
    ])
    model.fit(X_train, y_train)
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    train_mse = mean_squared_error(y_train, y_train_pred)
    test_mse = mean_squared_error(y_test, y_test_pred)
    train_errors.append(train_mse)
    test_errors.append(test_mse)

plt.plot(degrees, train_errors, label="Train Error", marker="o")
plt.plot(degrees, test_errors, label="Test Error", marker="o")
plt.xlabel("Polynomial Degree")
plt.ylabel("Mean Squared Error (MSE)")
plt.title("Overfitting Analysis")
plt.legend()
plt.show()

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

ridge = Ridge(alpha=10)
ridge.fit(X_train_scaled, y_train)
r2_train_ridge = r2_score(y_train, ridge.predict(X_train_scaled))
r2_test_ridge = r2_score(y_test, ridge.predict(X_test_scaled))

lasso = Lasso(alpha=1000)
lasso.fit(X_train_scaled, y_train)
r2_train_lasso = r2_score(y_train, lasso.predict(X_train_scaled))
r2_test_lasso = r2_score(y_test, lasso.predict(X_test_scaled))

r2_train_lin = r2_score(y_train, model.predict(X_train))
r2_test_lin = r2_score(y_test, model.predict(X_test))

r2_train_poly = r2_score(y_train, poly_model.predict(X_train))
r2_test_poly = r2_score(y_test, poly_model.predict(X_test))

results = pd.DataFrame({
    "Model": ["Linear", "Poly(2)", "Ridge(α=10)", "Lasso(α=1000)"],
    "Train R²": [r2_train_lin, r2_train_poly, r2_train_ridge, r2_train_lasso],
    "Test R²": [r2_test_lin, r2_test_poly, r2_test_ridge, r2_test_lasso]
})

print(results)

#Overfitting model ezerleyir orgenmir
#underfiting ise model tam orgene bilmedi
# 2
# ️# Niyə polynomial regression real həyatda faydalıdır?
# Chunki realda elaqeler  duz xetti (linear) deyil ekser hallarda eyridir elaqeler for instance :
# tecrube ve maash tecrube artdiqaca maash sureti artir amma bir muddetden sonra yavaslayir artim
# masin qiymeti ve yashi
# muherrik hecmi qiymeti
# yash ve saglamliq 0-30 yuksek , 30-60 stabil normal , 60 dan saglamliq gostericileri azalir yeni burda linear kecmir
# cunki 1 duz xett uzre artib azalmir gah artir gah stabil olur gahda dusur bunun ucun poly lazimdir
# model yaxsi orgernir en yaxsi ridge modelidi