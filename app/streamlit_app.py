import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LassoCV, RidgeCV
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


# =========================
# PAGE
# =========================

st.set_page_config(
    page_title="ML Dashboard",
    page_icon="📊",
    layout="wide"
)

# =========================
# STYLE
# =========================

st.markdown("""
<style>

.stApp{
background:#f4f7fd;
}

.block-container{
max-width:1400px;
}

.hero{
background:
linear-gradient(
135deg,
#07152f,
#2563eb
);

padding:32px;

border-radius:22px;

color:white;

margin-bottom:25px;
}

.card{
background:white;

padding:20px;

border-radius:18px;

box-shadow:
0 8px 20px rgba(0,0,0,.06);

margin-bottom:20px;
}

.metric-title{
font-size:14px;
color:#64748b;
}

.metric-value{
font-size:38px;
font-weight:700;
}

</style>
""",
unsafe_allow_html=True)

# =========================
# HERO
# =========================

st.markdown("""
<div class='hero'>

<h1>
Interactive Machine Learning Dashboard
</h1>

Upload any structured CSV dataset to explore,
visualize,
and build predictive models.

</div>
""",
unsafe_allow_html=True)

# =========================
# SIDEBAR
# =========================

st.sidebar.title("Dashboard Controls")

file = st.sidebar.file_uploader(
    "Upload CSV",
    type="csv"
)

seed = st.sidebar.slider(
    "Random State",
    1,
    100,
    42
)

test_ratio = st.sidebar.slider(
    "Test Size",
    0.1,
    0.4,
    0.2
)

show_raw = st.sidebar.checkbox(
    "Preview Uploaded Data"
)

# =========================
# HELPERS
# =========================

def clean_columns(df):

    rename = {

        "Age_08_04":"Age0804",

        "Age":"Age0804",

        "Fuel_Type":"FuelType",

        "CC":"cc"

    }

    return df.rename(
        columns=rename
    )


def evaluate(
name,
model,
Xtr,
Xte,
ytr,
yte
):

    model.fit(
        Xtr,
        ytr
    )

    pred=model.predict(Xte)

    return {

        "Model":name,

        "R2":
        r2_score(
            yte,
            pred
        ),

        "RMSE":
        np.sqrt(
            mean_squared_error(
                yte,
                pred
            )
        ),

        "MAE":
        mean_absolute_error(
            yte,
            pred
        ),

        "Pred":
        pred

    }


# =========================
# LOAD
# =========================

if file is None:

    st.info(
        "Upload CSV to begin"
    )

    st.stop()

source_df = pd.read_csv(file)

df = clean_columns(
    source_df.copy()
)

required=[

"Price",

"Age0804",

"KM",

"FuelType",

"HP",

"Automatic",

"cc",

"Doors",

"Weight"

]

missing = [

c

for c in required

if c not in df.columns

]

if missing:

    st.error(
        f"Missing columns: {missing}"
    )

    st.stop()

df=df[required]

for col in df.columns:

    if col!="FuelType":

        df[col]=pd.to_numeric(
            df[col],
            errors="coerce"
        )

        df[col]=df[col].fillna(
            df[col].median()
        )

df["FuelType"]=(
df["FuelType"]
.astype(str)
.fillna("Unknown")
)

# =========================
# RAW DATA
# =========================

if show_raw:

    st.markdown(
        "<div class='section'>",
        unsafe_allow_html=True
    )

    st.subheader(
        "Uploaded Dataset"
    )

    a,b,c=st.columns(3)

    a.metric(
        "Rows",
        source_df.shape[0]
    )

    b.metric(
        "Columns",
        source_df.shape[1]
    )

    c.metric(
        "Missing",
        int(
            source_df
            .isna()
            .sum()
            .sum()
        )
    )

    st.dataframe(
        source_df.head(20),
        use_container_width=True
    )

    st.markdown(
        "</div>",
        unsafe_allow_html=True
    )

# =========================
# METRICS
# =========================

m1,m2,m3,m4=st.columns(4)

cards=[

(
"Records",
f"{len(df):,}"
),

(
"Average Price",
f"€{df.Price.mean():,.0f}"
),

(
"Average Age",
f"{df.Age0804.mean():.1f}"
),

(
"Median KM",
f"{df.KM.median():,.0f}"
)

]

for col,(name,val) in zip(
[m1,m2,m3,m4],
cards
):

    with col:

        st.markdown(
f"""

<div class='card'>

<div class='metric-title'>
{name}
</div>

<div class='metric-value'>
{val}
</div>

</div>

""",

unsafe_allow_html=True
)

# =========================
# SUMMARY
# =========================

st.subheader(
"Summary Statistics"
)

summary=(
df
.select_dtypes(
include=np.number
)
.describe()
.T
.round(2)
)

st.dataframe(
summary,
use_container_width=True
)

# =========================
# VISUALS
# =========================

left,right=st.columns(2)

with left:

    fig=px.imshow(

        df.corr(
            numeric_only=True
        ),

        text_auto=True,

        title="Correlation"

    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

with right:

    fig=px.box(

        df,

        x="FuelType",

        y="Price",

        color="FuelType",

        title="Price by Category"

    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

# =========================
# MODEL
# =========================

X=pd.get_dummies(
df.drop(
columns="Price"
)
)

y=df["Price"]

X=StandardScaler().fit_transform(
X
)

Xtr,Xte,ytr,yte=(

train_test_split(

X,

y,

test_size=test_ratio,

random_state=seed

)

)

models=[

evaluate(
"Linear Regression",
LinearRegression(),
Xtr,
Xte,
ytr,
yte
),

evaluate(
"Lasso",
LassoCV(cv=5),
Xtr,
Xte,
ytr,
yte
),

evaluate(
"Ridge",
RidgeCV(cv=5),
Xtr,
Xte,
ytr,
yte
)

]

result=pd.DataFrame(
models
)

st.subheader(
"Model Performance"
)

st.dataframe(

result[
[
"Model",
"R2",
"RMSE",
"MAE"
]
],

use_container_width=True
)

best=max(
models,
key=lambda x:x["R2"]
)

st.success(
f"Best Model → {best['Model']}"
)

pred=pd.DataFrame({

"Actual":yte,

"Predicted":
best["Pred"]

})

fig=px.scatter(

pred,

x="Actual",

y="Predicted",

trendline="ols"

)

st.plotly_chart(
fig,
use_container_width=True
)