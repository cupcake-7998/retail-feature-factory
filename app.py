import streamlit as st
from pathlib import Path
import pandas as pd, numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
st.set_page_config(page_title="Retail Feature Factory",layout="wide")
st.title("📊 Retail Feature Factory")
st.caption("Retail Feature Factory | Retail analytics")
st.info("Why use it? Feature construction creates useful columns from existing ones. Use features available at prediction time; avoid target leakage.")
up=st.file_uploader("Upload your CSV (optional)",type=["csv"])
@st.cache_data
def sample(): return pd.read_csv(Path(__file__).with_name("retail_customer_orders.csv"))
data=pd.read_csv(up) if up else sample()
if data.empty:
    st.error("The CSV contains no rows. Upload a non-empty dataset.")
    st.stop()
st.write("Business problem: Create useful predictors and train a model to estimate order value.")
st.write("How it works: inspect data → apply the technique → review/export the result.")
st.dataframe(data.head(10),width="stretch")
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
if "OrderValue" not in data: st.error("CSV must contain OrderValue target."); st.stop()
if len(data)<5: st.error("Upload at least five rows to train and evaluate the model."); st.stop()
x=data.drop(columns="OrderValue").copy(); y=data["OrderValue"]
if x.shape[1]==0: st.error("CSV must include at least one predictor besides OrderValue."); st.stop()
if {"AnnualIncome","ItemsCount"}.issubset(x): x["IncomePerItem"]=x.AnnualIncome/x.ItemsCount.replace(0,np.nan)
if {"ItemsCount","DeliveryDays"}.issubset(x): x["ItemsPerDeliveryDay"]=x.ItemsCount/x.DeliveryDays.replace(0,np.nan)
if "DiscountRate" in x: x["DiscountBand"]=pd.cut(x.DiscountRate,[-.001,.1,.25,1],labels=["Low","Medium","High"])
st.write("New features:",[c for c in x if c not in data.columns]); st.dataframe(x.head())
num=x.select_dtypes("number").columns.tolist(); cat=x.select_dtypes(exclude="number").columns.tolist()
a,b,c,d1=train_test_split(x,y,test_size=.2,random_state=42)
pre=ColumnTransformer([("num",Pipeline([("imp",SimpleImputer(strategy="median")),("scale",StandardScaler())]),num),("cat",Pipeline([("imp",SimpleImputer(strategy="most_frequent")),("ohe",OneHotEncoder(handle_unknown="ignore"))]),cat)])
model=Pipeline([("pre",pre),("rf",RandomForestRegressor(n_estimators=160,random_state=42,n_jobs=-1))])
model.fit(a,c); p=model.predict(b)
m1,m2,m3=st.columns(3); m1.metric("MAE",f"{mean_absolute_error(d1,p):.1f}"); m2.metric("RMSE",f"{np.sqrt(mean_squared_error(d1,p)):.1f}"); m3.metric("R²",f"{r2_score(d1,p):.3f}")
st.dataframe(pd.DataFrame({"Actual":d1,"Predicted":p}).head(30))
