from __future__ import annotations

import io
import hashlib
import os
import re
import copy
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.io as pio
import streamlit as st
try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv=None
from scipy.stats import chi2_contingency, kruskal, pearsonr, spearmanr
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, roc_auc_score,
                             roc_curve, silhouette_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm

PALETTE={"ocean":"#5397AE","seafoam":"#A6C6C1","sand":"#E6E1CE","rose":"#DDBFB5","mauve":"#BAA6A5","ink":"#3D4749","muted":"#667174","paper":"#FAF8F4","surface":"#FFFFFF","line":"#E7E1DA"}
CHART_COLORS=["#5397AE","#7FAEA9","#D1ADA1","#A89391","#62777A","#B59D65"]
CORRELATION_SCALE=[[0,"#DDBFB5"],[0.5,"#E6E1CE"],[1,"#5397AE"]]
plotly_theme=copy.deepcopy(pio.templates["plotly_white"])
plotly_theme.layout.update(paper_bgcolor=PALETTE["paper"],plot_bgcolor=PALETTE["surface"],font={"family":"Manrope, sans-serif","color":PALETTE["ink"]},colorway=CHART_COLORS,xaxis={"gridcolor":PALETTE["line"],"zerolinecolor":PALETTE["mauve"],"linecolor":PALETTE["line"]},yaxis={"gridcolor":PALETTE["line"],"zerolinecolor":PALETTE["mauve"],"linecolor":PALETTE["line"]},legend={"bgcolor":"rgba(255,255,255,0.75)"})
pio.templates["data_lab"]=plotly_theme
pio.templates.default="data_lab"

if load_dotenv is not None:
    load_dotenv(dotenv_path=Path(__file__).parent/".env",override=False)

st.set_page_config(page_title="Data Lab", page_icon="◈", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');
:root{--ink:#3D4749;--muted:#667174;--line:#E7E1DA;--paper:#FAF8F4;--surface:#FFFFFF;--ocean:#5397AE;--seafoam:#A6C6C1;--sand:#E6E1CE;--rose:#DDBFB5;--mauve:#BAA6A5}
html,body,[class*="css"]{font-family:'Manrope',sans-serif;color:var(--ink)}
/* Keep viewers on the configured light theme and hide Streamlit's theme menu. */
div[data-testid="stToolbar"]{display:none!important}
.stApp{background:var(--paper)} .block-container{padding-top:2rem;max-width:1440px}
[data-testid="stSidebar"]{background:#F0F5F2;border-right:1px solid var(--line)}
[data-testid="stSidebar"] .block-container{padding-top:1.6rem}
.brand{font-weight:800;font-size:1.25rem;letter-spacing:-.04em;margin-bottom:1.7rem}
.brand span{color:var(--ocean)} .eyebrow{font:500 .68rem 'DM Mono';letter-spacing:.13em;text-transform:uppercase;color:#346F80}
h1{font-weight:800!important;letter-spacing:-.055em!important;font-size:2.45rem!important;margin:.25rem 0 .35rem!important}
.sub{color:var(--muted);font-size:.95rem;margin-bottom:1.6rem}
.panel{background:var(--surface);border:1px solid var(--line);border-radius:14px;padding:20px 22px;margin-bottom:14px}
.panel-title{font-size:.9rem;font-weight:700;margin-bottom:.2rem}.panel-note{color:var(--muted);font-size:.78rem}
[data-testid="stMetric"]{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:16px 18px}
[data-testid="stMetricLabel"]{color:var(--muted)} [data-testid="stMetricValue"]{font-weight:800;letter-spacing:-.04em}
.stButton>button{border-radius:8px;font-weight:700;border:1px solid var(--line)}
div[data-testid="stFileUploader"]{background:var(--surface);border:1px dashed var(--seafoam);border-radius:12px;padding:10px}
button[kind="primary"]{background:#3C788A!important;border-color:#3C788A!important;color:#fff!important}
button[kind="primary"]:hover{background:#326F82!important;border-color:#326F82!important;color:#fff!important}
.stButton>button:not([kind="primary"]):hover{border-color:var(--ocean)!important;color:#346F80!important}
a{color:#346F80}
code{font-family:'DM Mono'}
</style>
""", unsafe_allow_html=True)

WORKSPACE_SECTIONS=["Overview","Explore","Visualize","Text analysis","Clustering","Regression"]
SECTION_KEY_PREFIXES={
    "Overview":("overview_","clean_","binary_","quality_"),
    "Explore":("explore_",),
    "Visualize":("visualize_",),
    "Text analysis":("text_analysis_",),
    "Clustering":("clustering_",),
    "Regression":("regression_",),
}
OVERVIEW_WIDGET_KEYS=("active_columns","missing_action")
DATA_CONTEXT_KEYS=("workspace_active_columns","workspace_missing_action")

def is_section_control_key(key):
    return key in OVERVIEW_WIDGET_KEYS or key in DATA_CONTEXT_KEYS or any(
        key.startswith(prefix)
        for prefixes in SECTION_KEY_PREFIXES.values()
        for prefix in prefixes
    )

def is_page_widget_key(section,key):
    return (section=="Overview" and key in OVERVIEW_WIDGET_KEYS) or any(
        key.startswith(prefix) for prefix in SECTION_KEY_PREFIXES[section]
    )

def section_control_keys(section):
    return [
        key for key in st.session_state.keys()
        if key in DATA_CONTEXT_KEYS or is_page_widget_key(section,key)
    ]

def save_section_controls(section):
    values={key:copy.deepcopy(st.session_state[key]) for key in section_control_keys(section)}
    values["workspace_active_columns"]=copy.deepcopy(st.session_state.get("workspace_active_columns",[]))
    values["workspace_missing_action"]=st.session_state.get("workspace_missing_action","Keep missing values")
    saves=st.session_state.get("workspace_section_saves",{}).copy()
    saves[section]={
        "data_signature":st.session_state.get("data_signature"),
        "values":values,
    }
    st.session_state.workspace_section_saves=saves

def apply_section_controls(section):
    saves=st.session_state.get("workspace_section_saves",{})
    pending=st.session_state.get("workspace_pending_reset")
    if pending==section:
        for key in list(st.session_state.keys()):
            if is_page_widget_key(section,key):
                st.session_state.pop(key,None)
        saves.pop(section,None)
        st.session_state.workspace_section_saves=saves
        if section=="Overview" and "source_data" in st.session_state:
            st.session_state.active_columns=st.session_state.source_data.columns.tolist()
            st.session_state.missing_action="Keep missing values"
            st.session_state.workspace_active_columns=st.session_state.source_data.columns.tolist()
            st.session_state.workspace_missing_action="Keep missing values"
        st.session_state.workspace_pending_reset=None
        st.session_state.workspace_notice=(section,"reset")
        st.session_state.workspace_active_page=section
        return

    if st.session_state.get("workspace_active_page")!=section:
        saved=saves.get(section)
        if saved and saved.get("data_signature")==st.session_state.get("data_signature"):
            values=saved.get("values",{})
            for key,value in values.items():
                if key in ("active_columns","workspace_active_columns") and "source_data" in st.session_state:
                    value=[column for column in value if column in st.session_state.source_data.columns]
                if key=="active_columns":
                    st.session_state.workspace_active_columns=copy.deepcopy(value)
                    if section=="Overview":
                        st.session_state.active_columns=copy.deepcopy(value)
                elif key=="missing_action":
                    st.session_state.workspace_missing_action=value
                    if section=="Overview":
                        st.session_state.missing_action=value
                else:
                    st.session_state[key]=copy.deepcopy(value)
        elif saved:
            saves.pop(section,None)
            st.session_state.workspace_section_saves=saves
        elif section=="Overview":
            if "workspace_active_columns" in st.session_state:
                st.session_state.active_columns=copy.deepcopy(st.session_state.workspace_active_columns)
            if "workspace_missing_action" in st.session_state:
                st.session_state.missing_action=st.session_state.workspace_missing_action
        st.session_state.workspace_active_page=section

if "workspace_section_saves" not in st.session_state:
    st.session_state.workspace_section_saves={}

@st.cache_data
def demo_data():
    app_dir=Path(__file__).parent
    example_file="retail_customer_analytics.csv"
    example_paths=list(dict.fromkeys([
        app_dir/"data"/example_file,
        app_dir/example_file,
        app_dir/"BSAN340_Streamlit_App"/"data"/example_file,
        app_dir.parent/"data"/example_file,
        app_dir.parent/"BSAN340_Streamlit_App"/"data"/example_file,
        Path.cwd()/"data"/example_file,
    ]))
    for example_path in example_paths:
        if example_path.is_file():
            return pd.read_csv(example_path)
    searched=", ".join(str(path) for path in example_paths)
    raise FileNotFoundError(
        "The retail example dataset is not included in this deployment. Add "
        "data/retail_customer_analytics.csv to the GitHub repository and redeploy. "
        "Searched: " + searched
    )

def suggest_comparison_columns(frame, source_column, limit=5):
    """Rank compatible columns by association strength for one-click exploration."""
    source=frame[source_column]
    source_numeric=pd.api.types.is_numeric_dtype(source)
    ranked=[]
    for column in frame.columns:
        if column==source_column:
            continue
        pair=frame[[source_column,column]].dropna()
        if len(pair)<5 or pair[source_column].nunique()<2 or pair[column].nunique()<2:
            continue
        other_numeric=pd.api.types.is_numeric_dtype(frame[column])
        if source_numeric and other_numeric:
            try:
                score=abs(float(pair[source_column].corr(pair[column])))
                if np.isfinite(score): ranked.append((score,column))
            except (TypeError,ValueError):
                continue
        elif not source_numeric and not other_numeric:
            if pair[source_column].nunique()>20 or pair[column].nunique()>20:
                continue
            table=pd.crosstab(pair[source_column],pair[column])
            if table.shape[0]>1 and table.shape[1]>1:
                _,p_value,_,_=chi2_contingency(table)
                ranked.append((1-float(p_value),column))
        else:
            numeric_column=column if other_numeric else source_column
            category_column=source_column if other_numeric else column
            if pair[category_column].nunique()>20:
                continue
            groups=[group[numeric_column].to_numpy() for _,group in pair.groupby(category_column,observed=True)]
            groups=[group for group in groups if len(group)]
            if len(groups)>1:
                try:
                    _,p_value=kruskal(*groups)
                    ranked.append((1-float(p_value),column))
                except ValueError:
                    continue
    ranked.sort(key=lambda item:(item[0],item[1]),reverse=True)
    return [column for _,column in ranked[:limit]]

def suggest_regression_predictors(frame, outcome, candidates, limit=5):
    """Choose varied, low-cardinality candidates with the strongest univariate association."""
    ranked=suggest_comparison_columns(frame[[outcome]+candidates],outcome,limit=limit)
    return [column for column in ranked if column in candidates]

def suggest_clustering_features(frame, candidates, limit=5):
    """Prefer varied numeric features while avoiding near-duplicate measures."""
    varied=[column for column in candidates if frame[column].nunique(dropna=True)>1 and frame[column].notna().any()]
    selected=[]
    for column in varied:
        if all(abs(float(frame[[column,other]].corr().iloc[0,1]))<0.95 for other in selected):
            selected.append(column)
        if len(selected)>=limit:
            break
    return selected

def replace_source_data(frame, signature):
    st.session_state.workspace_section_saves={}
    for key in list(st.session_state.keys()):
        if is_section_control_key(key):
            st.session_state.pop(key,None)
    st.session_state.source_data=frame.copy()
    st.session_state.data_signature=signature
    st.session_state.active_columns=frame.columns.tolist()
    st.session_state.missing_action="Keep missing values"
    st.session_state.workspace_active_columns=frame.columns.tolist()
    st.session_state.workspace_missing_action="Keep missing values"
    st.session_state.created_columns=[]

def unique_derived_name(base_name, existing_columns, created_columns):
    if base_name not in existing_columns or base_name in created_columns:
        return base_name
    suffix=2
    while f"{base_name}_{suffix}" in existing_columns:
        suffix+=1
    return f"{base_name}_{suffix}"

def get_data():
    if "source_data" not in st.session_state:
        try:
            sample_frame=demo_data()
        except FileNotFoundError:
            st.error("The retail example CSV is missing from this deployment. Upload a CSV or Excel file in the sidebar, or add data/retail_customer_analytics.csv to the GitHub repository beside app.py and redeploy.")
            st.stop()
        replace_source_data(sample_frame, "sample")
    source=st.session_state.source_data
    selected=[column for column in st.session_state.get("workspace_active_columns",source.columns.tolist()) if column in source.columns]
    data=source.loc[:,selected].copy()
    action=st.session_state.get("workspace_missing_action","Keep missing values")
    if action=="Drop rows with empty cells":
        data=data.dropna(axis=0,how="any")
    elif action in ("Fill numeric gaps with mean","Fill numeric gaps with median"):
        numeric=data.select_dtypes(include=np.number).columns
        if len(numeric):
            values=data[numeric].mean() if action.endswith("mean") else data[numeric].median()
            data.loc[:,numeric]=data[numeric].fillna(values)
    return data

def is_text_column(series):
    """Recognize text columns across pandas object, string, and categorical dtypes."""
    if (
        pd.api.types.is_numeric_dtype(series)
        or pd.api.types.is_bool_dtype(series)
        or pd.api.types.is_datetime64_any_dtype(series)
    ):
        return False
    sample=series.dropna().head(100)
    return not sample.empty and any(isinstance(value,str) for value in sample)

def association_interpretation(statistic, p_value):
    strength=abs(float(statistic))
    level="very weak" if strength<0.1 else "weak" if strength<0.3 else "moderate" if strength<0.5 else "strong"
    direction="positive" if statistic>0 else "negative" if statistic<0 else "no"
    if p_value<0.05:
        evidence="The result is statistically distinguishable from zero at the 5% level."
    else:
        evidence="The sample does not provide clear evidence of an association at the 5% level."
    return f"This is a {level} {direction} association (r = {statistic:.3g}). {evidence} Association does not establish causation."

def significance_interpretation(p_value, test_name):
    if p_value<0.05:
        return f"{test_name} indicates evidence of a difference or relationship across the selected groups (p = {p_value:.4g}); inspect the table or plot to see where it occurs."
    return f"{test_name} does not show clear evidence of a difference or relationship at the 5% level (p = {p_value:.4g})."

def distribution_interpretation(series):
    observed=series.dropna()
    if observed.empty:
        return "No non-missing observations are available to summarize."
    if pd.api.types.is_numeric_dtype(observed):
        mean=float(observed.mean()); median=float(observed.median())
        skew=float(observed.skew()) if len(observed)>2 else 0.0
        shape="The distribution has a longer right tail." if skew>0.5 else "The distribution has a longer left tail." if skew< -0.5 else "The distribution is reasonably balanced around its center."
        return f"Among {len(observed):,} observed values, mean = {mean:.4g} and median = {median:.4g}. {shape} Missing: {series.isna().sum():,}."
    counts=observed.astype("object").value_counts()
    share=counts.iloc[0]/len(observed)*100
    return f"Most common level is {counts.index[0]} ({counts.iloc[0]:,} of {len(observed):,}, {share:.1f}%). There are {len(counts):,} observed levels and {series.isna().sum():,} missing values."

def encode_predictors(frame, predictors, references=None, categorical_terms=None, category_levels=None):
    """One-hot encode categorical predictors, honoring a chosen reference level."""
    references=references or {}
    categorical_terms=set(categorical_terms or [])
    category_levels=category_levels or {}
    design=frame[predictors].copy()
    for column in predictors:
        if column in categorical_terms or not pd.api.types.is_numeric_dtype(design[column]):
            observed=design[column].dropna().unique().tolist()
            categories=list(category_levels.get(column,sorted(observed,key=lambda value:str(value))))
            reference=references.get(column)
            if reference in categories:
                categories=[reference]+[value for value in categories if value!=reference]
            design[column]=pd.Categorical(design[column],categories=categories,ordered=False)
    return pd.get_dummies(design,drop_first=True,dtype=float)

def fit_ols_terms(model_data, outcome, terms, references=None, categorical_terms=None, category_levels=None):
    if terms:
        design=encode_predictors(model_data,terms,references,categorical_terms,category_levels)
        design=sm.add_constant(design,has_constant="add")
    else:
        design=pd.DataFrame({"const":np.ones(len(model_data))},index=model_data.index)
    return sm.OLS(model_data[outcome],design).fit()

def select_ols_terms(model_data, outcome, candidates, method, criterion, references=None, categorical_terms=None, category_levels=None):
    """Select whole source columns by minimizing AIC or BIC on fixed complete cases."""
    score_name=criterion.lower()
    selected=list(candidates) if method=="Backward" else []
    remaining=[term for term in candidates if term not in selected]
    current_fit=fit_ols_terms(model_data,outcome,selected,references,categorical_terms,category_levels)
    current_score=float(getattr(current_fit,score_name))
    trace=[{"Step":0,"Action":"Start","Term":"All candidate terms" if method=="Backward" else "Intercept only","AIC":current_fit.aic,"BIC":current_fit.bic}]
    step=0

    def best_candidate(terms, operation):
        tested=[]
        for term in terms:
            trial=(selected+[term]) if operation=="Add" else [item for item in selected if item!=term]
            fit=fit_ols_terms(model_data,outcome,trial,references,categorical_terms,category_levels)
            value=float(getattr(fit,score_name))
            if np.isfinite(value): tested.append((value,term,fit))
        return min(tested,key=lambda item:item[0]) if tested else None

    while True:
        changed=False
        if method in ("Forward","Stepwise") and remaining:
            best=best_candidate(remaining,"Add")
            if best and best[0] < current_score-1e-8:
                current_score,term,current_fit=best
                selected.append(term); remaining.remove(term); step+=1; changed=True
                trace.append({"Step":step,"Action":"Add","Term":term,"AIC":current_fit.aic,"BIC":current_fit.bic})
        if method in ("Backward","Stepwise") and selected:
            while selected:
                best=best_candidate(selected,"Remove")
                if not best or best[0] >= current_score-1e-8: break
                current_score,term,current_fit=best
                selected.remove(term); remaining.append(term); step+=1; changed=True
                trace.append({"Step":step,"Action":"Remove","Term":term,"AIC":current_fit.aic,"BIC":current_fit.bic})
        if not changed: break

    return selected,current_fit,pd.DataFrame(trace)

with st.sidebar:
    st.markdown('<div class="brand">◈ <span>data</span>lab</div>',unsafe_allow_html=True)
    st.markdown('<div class="eyebrow">WORKSPACE</div>',unsafe_allow_html=True)
    page=st.radio("Navigate",["Overview","Explore","Visualize","Text analysis","Clustering","Regression","AI assistant"],label_visibility="collapsed",key="workspace_page")
    st.divider()
    st.markdown('<div class="eyebrow">YOUR DATA</div>',unsafe_allow_html=True)
    up=st.file_uploader("Upload CSV or Excel",type=["csv","xlsx","xls"],label_visibility="collapsed")
    if up:
        try:
            upload_bytes=up.getvalue()
            signature=hashlib.sha256(upload_bytes).hexdigest()
            if signature not in (st.session_state.get("data_signature"),st.session_state.get("ignore_upload_signature")):
                loaded=pd.read_csv(io.BytesIO(upload_bytes)) if up.name.lower().endswith('.csv') else pd.read_excel(io.BytesIO(upload_bytes))
                replace_source_data(loaded,signature)
                st.session_state.ignore_upload_signature=None
                st.session_state.upload_message=f"Loaded {len(loaded):,} rows"
            if st.session_state.get("upload_message"): st.success(st.session_state.upload_message)
        except Exception as e: st.error(f"Could not read file: {e}")
    else:
        st.session_state.ignore_upload_signature=None
    if st.button("↻  Load retail customer sample",use_container_width=True):
        try:
            sample_frame=demo_data()
        except FileNotFoundError:
            st.error("The retail example CSV is missing from this deployment. Add data/retail_customer_analytics.csv to the GitHub repository beside app.py and redeploy.")
            st.stop()
        replace_source_data(sample_frame,"sample")
        st.session_state.ignore_upload_signature=hashlib.sha256(up.getvalue()).hexdigest() if up else None
        st.session_state.upload_message="Loaded the sample dataset"
        st.rerun()
    if page in WORKSPACE_SECTIONS:
        apply_section_controls(page)
    df=get_data()
    st.caption(f"{len(df):,} rows · {len(df.columns)} columns")
    st.markdown("<br><div class='panel-note'>A flexible workspace for exploring data and building statistical models.</div>",unsafe_allow_html=True)

df=get_data()
num=df.select_dtypes(include=np.number).columns.tolist()
cats=df.select_dtypes(exclude=np.number).columns.tolist()
st.markdown('<div class="eyebrow">DATA ANALYTICS WORKSPACE</div>',unsafe_allow_html=True)
st.title({"Overview":"A clearer view of your data.","Explore":"Explore your dataset.","Visualize":"Build a useful view.","Text analysis":"Find the signal in text.","Clustering":"Discover natural groups.","Regression":"Model relationships.","AI assistant":"Ask your data a question."}[page])
st.markdown('<div class="sub">Upload a dataset, explore patterns, and build interpretable models.</div>',unsafe_allow_html=True)

if page=="Overview":
    source=st.session_state.source_data
    if st.session_state.get("data_signature")=="sample":
        with st.expander("Business questions to explore with this sample",expanded=False):
            st.markdown("""
            This is a **synthetic retail customer dataset** built for practicing the app's analyses. It is not real customer information.

            - Which factors are associated with **12-month revenue**? Fit an OLS model, inspect diagnostics, evaluate a holdout sample, then enter a customer profile to get a prediction.
            - Which customer or campaign attributes relate to **conversion** or **churn**? Use logistic regression, classification rates, the confusion matrix, ROC, and AUC.
            - Do **satisfaction and review sentiment** agree? Compare VADER scores with review ratings and inspect outlying disagreements.
            - How do **sales channel, campaign, product category, and region** relate to orders, revenue, or churn? Use grouped summaries, suitable plots, and chi-square tests for categorical pairs.
            - Can customers be grouped by **income, tenure, sessions, spend, orders, and revenue**? Try K-means, compare the elbow chart and silhouette score, and review cluster profiles.
            - Which words and phrases appear most often in customer reviews? Use text analysis and compare the patterns with ratings.
            """)
    st.markdown('<div class="panel-title">Clean and prepare data</div><div class="panel-note">Create analysis-ready copies while preserving the original columns. Review suggested unit conversions before applying them.</div><br>',unsafe_allow_html=True)
    scale_tab,group_tab,binary_tab=st.tabs(["Scale numeric units","Group category levels","Label binary 0/1 fields"])
    with scale_tab:
        numeric_source=source.select_dtypes(include=np.number).columns.tolist()
        if not numeric_source:
            st.info("This dataset has no numeric columns to scale.")
        else:
            scale_col=st.selectbox("Numeric variable",numeric_source,key="clean_scale_column")
            scale_name=scale_col.lower()
            area_name=bool(re.search(r"sq\s*\.?\s*ft|sqft|square[_ ]?(foot|feet|footage)|floor[_ ]?area",scale_name))
            money_name=bool(re.search(r"dollar|currency|amount|amt|usd|price|cost|expense|revenue|income|budget|balance|limit|salary|wage|sales|payment|value",scale_name))
            max_abs=pd.to_numeric(source[scale_col],errors="coerce").abs().max()
            suggestion=1000 if area_name else (10000 if money_name and pd.notna(max_abs) and max_abs>=1000 else 1000)
            suggestions=["1,000","10,000","100,000","Custom"]
            default_option={1000:0,10000:1,100000:2}.get(suggestion,0)
            factor_choice=st.selectbox("Divide by",suggestions,index=default_option,key="clean_scale_factor")
            if factor_choice=="Custom":
                divisor=float(st.number_input("Custom divisor",min_value=0.000001,value=1000.0,step=1000.0,format="%.6f",key="clean_scale_custom_factor"))
            else:
                divisor=float(factor_choice.replace(",",""))
            suffix=f"{divisor:g}".replace(".","_")
            scale_output=unique_derived_name(f"{scale_col}_per_{suffix}",source.columns.tolist(),st.session_state.get("created_columns",[]))
            st.caption(f"Suggested divisor: {suggestion:,} based on the column name and values. Current absolute maximum: {max_abs:,.3g}. Output column: {scale_output}.")
            if st.button("Create scaled copy",key="create_scaled_variable",type="primary"):
                updated=source.copy()
                updated[scale_output]=pd.to_numeric(updated[scale_col],errors="coerce")/divisor
                st.session_state.source_data=updated
                st.session_state.created_columns=list(dict.fromkeys(st.session_state.get("created_columns",[])+[scale_output]))
                active=st.session_state.get("active_columns",source.columns.tolist())
                st.session_state.active_columns=list(dict.fromkeys(active+[scale_output]))
                st.success(f"Created {scale_output}; the original {scale_col} is unchanged. The new column expresses each value in units of {divisor:g} {scale_col} units.")
                source=updated
    with group_tab:
        groupable=[column for column in source.columns if (not pd.api.types.is_numeric_dtype(source[column]) or source[column].nunique(dropna=True)<=50)]
        if not groupable:
            st.info("No categorical or low-cardinality columns are available to group.")
        else:
            group_col=st.selectbox("Variable whose levels to combine",groupable,key="clean_group_column")
            group_levels=sorted(source[group_col].dropna().unique().tolist(),key=lambda value:str(value))
            merge_levels=st.multiselect("Select levels to combine",group_levels,key=f"clean_group_levels_{group_col}")
            new_level=st.text_input("Label for combined level",value="Other",key=f"clean_group_label_{group_col}")
            group_output=unique_derived_name(f"{group_col}_grouped",source.columns.tolist(),st.session_state.get("created_columns",[]))
            st.caption(f"Creates {group_output} and retains the original {group_col} variable.")
            if st.button("Create grouped variable",key="create_grouped_variable",disabled=len(merge_levels)<2 or not new_level.strip()):
                updated=source.copy()
                values=updated[group_col].astype("object")
                updated[group_output]=values.where(~updated[group_col].isin(merge_levels),new_level.strip())
                st.session_state.source_data=updated
                st.session_state.created_columns=list(dict.fromkeys(st.session_state.get("created_columns",[])+[group_output]))
                active=st.session_state.get("active_columns",source.columns.tolist())
                st.session_state.active_columns=list(dict.fromkeys(active+[group_output]))
                st.success(f"Created {group_output} with {len(merge_levels)} levels combined as {new_level.strip()}.")
                st.caption(f"What stands out: {len(merge_levels)} levels are now represented by the single {new_level.strip()} group; compare its row count with the remaining levels before using it in a model.")
                source=updated
    with binary_tab:
        binary_source=[]
        for column in source.columns:
            values=source[column].dropna()
            numeric_values=pd.to_numeric(values,errors="coerce")
            if not values.empty and numeric_values.notna().all() and set(numeric_values.unique())=={0,1}:
                binary_source.append(column)
        if not binary_source:
            st.info("No fields containing both 0 and 1 values are available to label.")
        else:
            default_binary=binary_source.index("churned") if "churned" in binary_source else 0
            binary_col=st.selectbox("Binary 0/1 variable",binary_source,index=default_binary,key="binary_label_source")
            label_col=unique_derived_name(f"{binary_col}_label",source.columns.tolist(),st.session_state.get("created_columns",[]))
            label_controls=st.columns(2)
            zero_label=label_controls[0].text_input("Label for 0",value="No",key=f"binary_zero_label_{binary_col}").strip()
            one_label=label_controls[1].text_input("Label for 1",value="Yes",key=f"binary_one_label_{binary_col}").strip()
            st.caption(f"Creates {label_col}: 0 → {zero_label or '…'}, 1 → {one_label or '…'}. The original numeric field remains available for modeling.")
            invalid_labels=not zero_label or not one_label or zero_label.casefold()==one_label.casefold()
            if st.button("Create labeled category",key="create_binary_label",type="primary",disabled=invalid_labels):
                updated=source.copy()
                numeric_values=pd.to_numeric(updated[binary_col],errors="coerce")
                updated[label_col]=pd.Categorical(numeric_values.map({0:zero_label,1:one_label}),categories=[zero_label,one_label])
                st.session_state.source_data=updated
                st.session_state.created_columns=list(dict.fromkeys(st.session_state.get("created_columns",[])+[label_col]))
                active=st.session_state.get("active_columns",source.columns.tolist())
                st.session_state.active_columns=list(dict.fromkeys(active+[label_col]))
                st.success(f"Created {label_col}. Use it for categorical comparisons in Explore or as a category in Visualize; {binary_col} remains numeric for logistic regression.")
                label_counts=updated[label_col].value_counts(dropna=False)
                st.caption(f"What stands out: {zero_label} (0) occurs {int(label_counts.get(zero_label,0)):,} times and {one_label} (1) occurs {int(label_counts.get(one_label,0)):,} times. Check this class balance when choosing model metrics.")
                source=updated
    created_columns=[column for column in st.session_state.get("created_columns",[]) if column in source.columns]
    if created_columns:
        remove_col=st.selectbox("Created variables to remove",created_columns,key="clean_remove_column")
        if st.button("Remove selected created variable",key="remove_created_variable"):
            source=source.drop(columns=[remove_col])
            st.session_state.source_data=source
            st.session_state.active_columns=[column for column in st.session_state.get("active_columns",[]) if column!=remove_col]
            st.session_state.created_columns=[column for column in created_columns if column!=remove_col]
            st.rerun()
    st.divider()
    st.markdown('<div class="panel-title">Variables and missing data</div><div class="panel-note">Choose which columns are active. All summaries and analyses use the selected columns.</div>',unsafe_allow_html=True)
    all_cols,none_cols=st.columns([1,1])
    if all_cols.button("Select all variables",use_container_width=True):
        st.session_state.active_columns=source.columns.tolist()
        st.rerun()
    if none_cols.button("Clear selection",use_container_width=True):
        st.session_state.active_columns=[]
        st.rerun()
    st.multiselect("Active variables",options=source.columns.tolist(),key="active_columns",help="Remove a variable from the selection to exclude it from summaries, charts, and models.")
    action_options=["Keep missing values","Drop rows with empty cells","Fill numeric gaps with mean","Fill numeric gaps with median"]
    current_action=st.session_state.get("missing_action","Keep missing values")
    st.selectbox("Missing data treatment",action_options,index=action_options.index(current_action) if current_action in action_options else 0,key="missing_action",help="Dropping removes rows with a blank in any active variable. Mean and median fill only active numeric columns; blank categorical cells are retained.")
    st.session_state.workspace_active_columns=copy.deepcopy(st.session_state.active_columns)
    st.session_state.workspace_missing_action=st.session_state.missing_action
    df=get_data()
    num=df.select_dtypes(include=np.number).columns.tolist()
    cats=df.select_dtypes(exclude=np.number).columns.tolist()
    st.caption(f"Showing {len(df):,} of {len(source):,} source rows · {len(df.columns)} of {len(source.columns)} active variables · {int(df.isna().sum().sum()):,} missing cells remaining")
    if not df.columns.tolist(): st.info("Select one or more variables to show their summaries.")
    if st.session_state.missing_action.startswith("Fill numeric") and not num:
        st.warning("This treatment needs at least one active numeric variable.")
    a,b,c,d=st.columns(4)
    a.metric("Observations",f"{len(df):,}"); b.metric("Variables",len(df.columns)); c.metric("Numeric fields",len(num)); d.metric("Missing cells",f"{int(df.isna().sum().sum()):,}")
    left,right=st.columns([1.35,1])
    with left:
        st.markdown('<div class="panel-title">Dataset preview</div><div class="panel-note">A quick look at the first rows</div>',unsafe_allow_html=True)
        st.dataframe(df.head(8),use_container_width=True,hide_index=True)
    with right:
        st.markdown('<div class="panel-title">Column types</div><div class="panel-note">Composition of your dataset</div>',unsafe_allow_html=True)
        typ=pd.DataFrame({"Type":["Numeric","Categorical","Date/time"],"Columns":[len(num),len(cats),len(df.select_dtypes(include=['datetime']).columns)]})
        st.plotly_chart(px.pie(typ,names="Type",values="Columns",hole=.68,color_discrete_sequence=CHART_COLORS),use_container_width=True)
        if typ["Columns"].sum():
            dominant_type=typ.loc[typ["Columns"].idxmax()]
            st.caption(f"What stands out: {dominant_type['Type']} fields make up {dominant_type['Columns']/typ['Columns'].sum():.0%} of the active columns.")
    st.markdown('<div class="panel-title">Data quality</div><div class="panel-note">Missing values and uniqueness by column</div>',unsafe_allow_html=True)
    quality=pd.DataFrame({"Column":df.columns,"Type":[str(x) for x in df.dtypes],"Missing":df.isna().sum().values,"Missing %":(df.isna().mean()*100).round(1).values,"Unique":df.nunique().values})
    st.dataframe(quality,use_container_width=True,hide_index=True)
    if not quality.empty:
        highest_missing=quality.sort_values("Missing %",ascending=False).iloc[0]
        st.caption(f"What stands out: {highest_missing['Column']} has the most missing data ({highest_missing['Missing %']:.1f}%). Use the Missing column and Unique counts to identify fields that may need cleaning or may function as identifiers.")
    duplicate_rows=int(df.duplicated().sum()) if len(df.columns) else 0
    duplicate_id_col=st.selectbox("Optional identifier to check for duplicate values",["None"]+df.columns.tolist(),key="quality_identifier")
    duplicate_ids=int(df[duplicate_id_col].duplicated().sum()) if duplicate_id_col!="None" else None
    q1,q2=st.columns(2); q1.metric("Duplicate rows",f"{duplicate_rows:,}")
    q2.metric("Duplicate identifier values",f"{duplicate_ids:,}" if duplicate_ids is not None else "Select an identifier")
    st.caption(f"What stands out: {duplicate_rows:,} rows exactly duplicate another row across active fields."+(f" The selected identifier {duplicate_id_col} repeats in {duplicate_ids:,} rows." if duplicate_ids is not None else " Choose an identifier above to check for repeated IDs."))
elif page=="Explore":
    if not len(df.columns): st.info("Select active variables in Overview to begin exploring.")
    else:
        x=st.selectbox("Variable to analyze",df.columns.tolist(),key="explore_variable")
        view=st.radio("Explore",["Distribution + summary","Relationships"],horizontal=True,key="explore_view_compact")
        st.markdown("#### Results")
        if view=="Distribution + summary":
            if pd.api.types.is_numeric_dtype(df[x]):
                st.plotly_chart(px.histogram(df,x=x,marginal="box",color_discrete_sequence=CHART_COLORS,template="data_lab",title=f"Distribution of {x}"),use_container_width=True)
                st.caption("What stands out: "+distribution_interpretation(df[x]))
            else:
                category_values=df[x].astype("object").where(df[x].notna(),"(missing)")
                freq=category_values.value_counts().head(30).rename_axis(x).reset_index(name="Count")
                freq["Share %"]=(freq["Count"]/len(df)*100).round(2)
                st.plotly_chart(px.bar(freq,x="Count",y=x,orientation="h",template="data_lab",title=f"Frequency of {x}",color_discrete_sequence=CHART_COLORS),use_container_width=True)
                st.dataframe(freq,use_container_width=True,hide_index=True)
                st.caption("What stands out: "+distribution_interpretation(df[x]))
            if pd.api.types.is_numeric_dtype(df[x]):
                st.markdown("#### Summary for the same variable")
                summary=df[x].describe().to_frame("Value").rename(index={"count":"Count","mean":"Mean","std":"Std. dev.","min":"Minimum","25%":"25th percentile","50%":"Median","75%":"75th percentile","max":"Maximum"})
                summary.loc["Missing"]=[int(df[x].isna().sum())]
                st.dataframe(summary.style.format(precision=3),use_container_width=True)
        elif view=="Relationships":
            compare_options=[column for column in df.columns if column!=x]
            if st.button("Automatically generate comparisons",key="auto_explore_compare",help="Choose up to five compatible variables with the strongest observed associations for this variable. Review the results as exploratory leads."):
                st.session_state.explore_compare_variables=suggest_comparison_columns(df,x,limit=5)
            st.caption("Auto-generated comparisons favor stronger observed correlations or group relationships; treat them as leads for review.")
            compared=st.multiselect("Compare with (choose one or more)",compare_options,key="explore_compare_variables")
            chart_style=st.selectbox("Categorical pair bar style",["Dodged counts","Stacked counts","Filled (row percentages)"],help="Used when both selected variables are categorical.",key="explore_category_chart_style")
            if not compared:
                st.info("Select one or more variables to compare with the variable above.")
            for pair_number,y in enumerate(compared):
                with st.expander(f"{x} compared with {y}",expanded=True):
                    x_is_numeric=pd.api.types.is_numeric_dtype(df[x])
                    y_is_numeric=pd.api.types.is_numeric_dtype(df[y])
                    pair=df[[x,y]].dropna()
                    if x_is_numeric and y_is_numeric:
                        if len(pair)<3 or pair[x].nunique()<2 or pair[y].nunique()<2:
                            st.info("At least three complete, non-constant pairs are needed for a correlation and scatter plot.")
                        else:
                            method=st.selectbox("Correlation measure",["Pearson","Spearman"],key=f"explore_corr_method_{pair_number}_{x}_{y}")
                            statistic,p_value=(pearsonr(pair[x],pair[y]) if method=="Pearson" else spearmanr(pair[x],pair[y]))
                            a,b,c=st.columns(3); a.metric(method+" correlation",f"{statistic:.3f}"); b.metric("p-value",f"{p_value:.4g}"); c.metric("Complete pairs",f"{len(pair):,}")
                            fig=px.scatter(pair,x=x,y=y,trendline="ols",template="data_lab",color_discrete_sequence=CHART_COLORS,title=f"{y} vs. {x} with OLS trend line")
                            st.plotly_chart(fig,use_container_width=True)
                            st.info("What stands out: "+association_interpretation(statistic,p_value))
                            st.caption("Correlation describes the strength of a linear or rank association; it does not establish cause and effect.")
                    elif not x_is_numeric and not y_is_numeric:
                        if pair.empty:
                            st.info("No complete pairs are available for this comparison.")
                        else:
                            counts=pd.crosstab(pair[x],pair[y])
                            st.markdown("**Contingency table (counts)**")
                            st.dataframe(counts,use_container_width=True)
                            if counts.shape[0]<2 or counts.shape[1]<2:
                                st.info("A chi-square test needs at least two observed categories in each variable.")
                            else:
                                chi2,p_value,dof,expected=chi2_contingency(counts)
                                a,b,c=st.columns(3); a.metric("Chi-square",f"{chi2:.3f}"); b.metric("Degrees of freedom",int(dof)); c.metric("p-value",f"{p_value:.4g}")
                                st.caption(f"Complete pairs: {len(pair):,}. Expected cell count below 5 in {(expected<5).sum():,} of {expected.size:,} cells.")
                                top_pair=counts.stack().idxmax(); top_count=int(counts.stack().max())
                                row_shares=counts.div(counts.sum(axis=1).replace(0,np.nan),axis=0)
                                share_range=(row_shares.max()-row_shares.min()).max()*100
                                st.info(f"What stands out: the most frequent combination is {x} = {top_pair[0]} with {y} = {top_pair[1]} ({top_count:,} rows). The share of the most varying {y} level differs by up to {share_range:.1f} percentage points across {x} groups. "+significance_interpretation(p_value,"Chi-square test"))
                            if chart_style=="Filled (row percentages)":
                                plot_table=counts.div(counts.sum(axis=1),axis=0).mul(100)
                                plot_data=plot_table.stack().rename("Percent").reset_index()
                                fig=px.bar(plot_data,x=x,y="Percent",color=y,barmode="stack",template="data_lab",labels={"Percent":"Percent within category"},title=f"{y} mix within each {x} category",color_discrete_sequence=CHART_COLORS)
                                fig.update_yaxes(range=[0,100])
                            else:
                                plot_data=counts.stack().rename("Count").reset_index()
                                mode="group" if chart_style=="Dodged counts" else "stack"
                                fig=px.bar(plot_data,x=x,y="Count",color=y,barmode=mode,template="data_lab",title=f"{y} counts across {x} categories",color_discrete_sequence=CHART_COLORS)
                            st.plotly_chart(fig,use_container_width=True)
                    else:
                        numeric_col=x if x_is_numeric else y
                        category_col=y if x_is_numeric else x
                        if pair.empty:
                            st.info("No complete pairs are available for this comparison.")
                        else:
                            graph=st.selectbox("Numeric-by-category graph",["Box plot","Violin plot","Box plot with points"],key=f"explore_num_cat_graph_{pair_number}_{x}_{y}")
                            if graph=="Violin plot":
                                fig=px.violin(pair,x=category_col,y=numeric_col,color=category_col,box=True,points="outliers",template="data_lab",title=f"{numeric_col} by {category_col}")
                            else:
                                fig=px.box(pair,x=category_col,y=numeric_col,color=category_col,points="all" if graph=="Box plot with points" else "outliers",template="data_lab",title=f"{numeric_col} by {category_col}")
                            st.plotly_chart(fig,use_container_width=True)
                            groups=pair.groupby(category_col,observed=True)[numeric_col]
                            group_summary=groups.agg(["count","mean","median","std"]).rename(columns={"count":"Count","mean":"Mean","median":"Median","std":"Std. dev."}).reset_index()
                            st.dataframe(group_summary.style.format({"Mean":"{:.3f}","Median":"{:.3f}","Std. dev.":"{:.3f}"}),use_container_width=True,hide_index=True)
                            if not group_summary.empty:
                                highest=group_summary.loc[group_summary["Mean"].idxmax()]
                                lowest=group_summary.loc[group_summary["Mean"].idxmin()]
                                st.caption(f"What stands out: {category_col} = {highest[category_col]} has the highest mean {numeric_col} ({highest['Mean']:.4g}); {lowest[category_col]} has the lowest ({lowest['Mean']:.4g}).")
                            samples=[values.dropna().to_numpy() for _,values in groups]
                            samples=[values for values in samples if len(values)]
                            if len(samples)>=2:
                                try:
                                    test_stat,p_value=kruskal(*samples)
                                    a,b,c=st.columns(3); a.metric("Kruskal–Wallis H",f"{test_stat:.3f}"); b.metric("p-value",f"{p_value:.4g}"); c.metric("Groups",len(samples))
                                    st.info(significance_interpretation(p_value,"Kruskal–Wallis test"))
                                    st.caption("The Kruskal–Wallis test checks whether the numeric outcome distributions differ across categories.")
                                except ValueError as error:
                                    st.info(f"The group test could not be calculated: {error}")
elif page=="Visualize":
    st.markdown('<div class="panel-title">Chart builder</div><div class="panel-note">Choose the chart you want to build from your selected variables.</div><br>',unsafe_allow_html=True)
    chart_options=["Distribution · histogram","Compare · box plot","Relationship · scatter plot","Category · bar chart","Correlation · heatmap"]
    if st.session_state.get("visualize_chart") not in chart_options:
        st.session_state.visualize_chart=chart_options[0]
    chart=st.selectbox("Visualization",chart_options,label_visibility="collapsed",key="visualize_chart")
    summary_variables=[]
    if chart in ["Distribution · histogram","Compare · box plot"]:
        if not num: st.info("Add a numeric column to make a distribution chart.")
        else:
            x=st.selectbox("Numeric variable",num,key="visualize_hist_variable")
            summary_variables=[x]
            group_options=["None"]+cats
            if st.button("Automatically choose the strongest category split",key="auto_visualize_group",disabled=not cats):
                suggested=suggest_comparison_columns(df,x,limit=len(df.columns))
                best_group=next((column for column in suggested if column in cats),None)
                st.session_state.visualize_hist_group=best_group or "None"
            group=st.selectbox("Split by category (optional)",group_options,key="visualize_hist_group")
            if chart.startswith("Distribution"):
                fig=px.histogram(df,x=x,color=group if group!="None" else None,marginal="box",template="data_lab",color_discrete_sequence=CHART_COLORS)
            else:
                fig=px.box(df,x=group if group!="None" else None,y=x,color=group if group!="None" else None,points="outliers",template="data_lab",color_discrete_sequence=CHART_COLORS)
            st.plotly_chart(fig,use_container_width=True)
            if group!="None":
                grouped=df.groupby(group,dropna=False)[x].agg(["mean","median","count"]).dropna(subset=["mean"])
                if not grouped.empty:
                    high=grouped["mean"].idxmax(); low=grouped["mean"].idxmin()
                    st.caption(f"What stands out: {group} = {high} has the highest average {x} ({grouped.loc[high,'mean']:.4g}); {low} has the lowest ({grouped.loc[low,'mean']:.4g}).")
            else:
                st.caption("What stands out: "+distribution_interpretation(df[x]))
    elif chart=="Relationship · scatter plot":
        if len(num)<2: st.info("Choose at least two numeric columns to visualize a relationship.")
        else:
            if st.button("Automatically generate a scatter comparison",key="auto_visualize_scatter",help="Selects the numeric pair with the strongest observed correlation and, when useful, a related categorical color grouping."):
                candidate_pairs=[]
                for i,x_candidate in enumerate(num):
                    for y_candidate in num[i+1:]:
                        pair=df[[x_candidate,y_candidate]].dropna()
                        if len(pair)>=3 and pair[x_candidate].nunique()>1 and pair[y_candidate].nunique()>1:
                            corr_value=abs(float(pair[x_candidate].corr(pair[y_candidate])))
                            if np.isfinite(corr_value): candidate_pairs.append((corr_value,x_candidate,y_candidate))
                if candidate_pairs:
                    _,auto_x,auto_y=max(candidate_pairs)
                    st.session_state.visualize_scatter_x=auto_x
                    st.session_state.visualize_scatter_y=auto_y
                    suggested=suggest_comparison_columns(df,auto_y,limit=len(df.columns))
                    st.session_state.visualize_scatter_color=next((column for column in suggested if column in cats),"None")
            x=st.selectbox("X axis",num,key="visualize_scatter_x"); y=st.selectbox("Y axis",[v for v in num if v!=x],key="visualize_scatter_y"); color=st.selectbox("Color by (optional)",["None"]+cats,key="visualize_scatter_color")
            summary_variables=[x,y]
            fitline=st.checkbox("Add linear trend line",value=True,key="visualize_fitline")
            scatter_data=df[[x,y]].dropna()
            st.plotly_chart(px.scatter(df,x=x,y=y,color=color if color!="None" else None,trendline="ols" if fitline else None,template="data_lab",color_discrete_sequence=CHART_COLORS),use_container_width=True)
            if len(scatter_data)>=3 and scatter_data[x].nunique()>1 and scatter_data[y].nunique()>1:
                corr_value=float(scatter_data[x].corr(scatter_data[y]))
                st.info(f"What stands out: {association_interpretation(corr_value,1.0 if len(scatter_data)<3 else pearsonr(scatter_data[x],scatter_data[y]).pvalue)} The fitted trend line summarizes association; it does not show causation.")
    elif chart=="Category · bar chart":
        if not cats: st.info("Add a categorical column to make a frequency chart.")
        else:
            category=st.selectbox("Category",cats,key="visualize_category")
            if num and st.button("Automatically choose the strongest measure",key="auto_visualize_bar_measure",help="Ranks numeric measures by how strongly their values differ across this category's levels."):
                suggested=suggest_comparison_columns(df,category,limit=len(df.columns))
                st.session_state.visualize_measure=next((column for column in suggested if column in num),"Count")
            metric=st.selectbox("Measure",["Count"]+num,key="visualize_measure")
            summary_variables=[metric] if metric!="Count" else []
            if metric=="Count": summary=df[category].fillna("(missing)").value_counts().head(30).rename_axis(category).reset_index(name="Count")
            else: summary=df.groupby(category,dropna=False)[metric].mean().sort_values(ascending=False).head(30).rename("Mean").reset_index()
            value="Count" if metric=="Count" else "Mean"
            st.plotly_chart(px.bar(summary.sort_values(value),x=value,y=category,orientation="h",template="data_lab",color_discrete_sequence=CHART_COLORS),use_container_width=True)
            st.dataframe(summary,use_container_width=True,hide_index=True)
            if not summary.empty:
                top=summary.loc[summary[value].idxmax()]
                bottom=summary.loc[summary[value].idxmin()]
                st.caption(f"What stands out: {top[category]} leads on {value.lower()} ({top[value]:.4g}); {bottom[category]} is lowest ({bottom[value]:.4g}).")
    elif chart=="Correlation · heatmap":
        if len(num)<2: st.info("Add at least two numeric variables to calculate correlations.")
        else:
            if st.button("Automatically choose related variables",key="auto_visualize_corr_variables",help="Selects the variables that form the strongest numeric correlations for a compact heatmap."):
                pair_scores=[]
                for i,left in enumerate(num):
                    for right in num[i+1:]:
                        pair=df[[left,right]].dropna()
                        if len(pair)>=3 and pair[left].nunique()>1 and pair[right].nunique()>1:
                            correlation=abs(float(pair[left].corr(pair[right])))
                            if np.isfinite(correlation): pair_scores.append((correlation,left,right))
                chosen=[]
                for _,left,right in sorted(pair_scores,reverse=True):
                    for column in (left,right):
                        if column not in chosen: chosen.append(column)
                    if len(chosen)>=8: break
                st.session_state.visualize_corr_variables=chosen[:8] if len(chosen)>=2 else num[:min(8,len(num))]
            corr_variables=st.multiselect("Variables in heatmap",num,default=num,key="visualize_corr_variables")
            summary_variables=list(corr_variables)
            method=st.selectbox("Correlation method",["pearson","spearman","kendall"],key="visualize_corr_method")
            if len(corr_variables)<2:
                st.info("Select at least two numeric variables.")
            else:
                corr=df[corr_variables].corr(method=method)
                st.plotly_chart(px.imshow(corr,text_auto=".2f",zmin=-1,zmax=1,color_continuous_scale=CORRELATION_SCALE,aspect="auto",template="data_lab",labels={"color":"Correlation"}),use_container_width=True)
                st.dataframe(corr.style.format("{:.3f}"),use_container_width=True)
                upper=corr.where(np.triu(np.ones(corr.shape),k=1).astype(bool)).stack()
                if not upper.empty:
                    strongest=upper.abs().idxmax(); value=float(upper.loc[strongest])
                    st.caption(f"What stands out: {strongest[0]} and {strongest[1]} have the strongest pairwise {method} relationship (r = {value:.3f}, {('positive' if value>0 else 'negative')} direction). This is descriptive and does not establish cause and effect.")
    else:
        st.info("This dataset has no numeric or categorical fields available for a chart. Summary tables are below.")
    selected_numeric=[column for column in dict.fromkeys(summary_variables) if column in num]
    if selected_numeric:
        st.markdown("#### Summary statistics for selected variables")
        numeric_summary=df[selected_numeric].describe().T.rename(columns={"count":"Count","mean":"Mean","std":"Std. dev.","min":"Minimum","25%":"25th pct.","50%":"Median","75%":"75th pct.","max":"Maximum"})
        numeric_summary.insert(1,"Missing",df[selected_numeric].isna().sum())
        numeric_summary.insert(2,"Missing %",(df[selected_numeric].isna().mean()*100).round(1))
        st.dataframe(numeric_summary.style.format(precision=2),use_container_width=True)
        st.caption(f"Showing summary statistics only for the selected numeric field(s): {', '.join(selected_numeric)}. For count-based category charts, use the chart table above.")
    elif chart=="Category · bar chart" and st.session_state.get("visualize_measure")=="Count":
        st.caption("This count chart summarizes a categorical variable; its counts are shown in the chart table above.")
elif page=="Text analysis":
    text_cols=[c for c in df.columns if is_text_column(df[c])]
    if not text_cols:
        source_text_cols=[c for c in st.session_state.source_data.columns if is_text_column(st.session_state.source_data[c])]
        inactive_text_cols=[c for c in source_text_cols if c not in df.columns]
        if inactive_text_cols:
            st.info("Text fields are available in the loaded dataset but are not active. Add one in Overview, or use the button below.")
            if st.button("Add text fields to active variables"):
                active=st.session_state.get("active_columns",[])
                st.session_state.active_columns=list(dict.fromkeys(active+inactive_text_cols))
                st.rerun()
        else:
            st.info("Upload a dataset with a text column to get started.")
    else:
        col=st.selectbox("Text column",text_cols,key="text_analysis_column"); texts=df[col].dropna().astype(str); st.caption(f"Analyzing {len(texts):,} non-empty entries")
        t1,t2,t3,t4=st.tabs(["Sentiment","Common phrases","Text quality","Text preview"])
        with t1:
            try:
                from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
                analyzer=SentimentIntensityAnalyzer()
                scores=texts.map(lambda v: analyzer.polarity_scores(v)['compound'])
                label=scores.map(lambda x:"Positive" if x>=.05 else "Negative" if x<=-.05 else "Neutral")
                cc=st.columns(3); cc[0].metric("Positive",f"{(label=='Positive').mean():.0%}"); cc[1].metric("Neutral",f"{(label=='Neutral').mean():.0%}"); cc[2].metric("Negative",f"{(label=='Negative').mean():.0%}")
                st.plotly_chart(px.histogram(pd.DataFrame({"VADER compound score":scores}),x="VADER compound score",nbins=24,color_discrete_sequence=CHART_COLORS),use_container_width=True)
                st.dataframe(pd.DataFrame({"Text":texts,"VADER score":scores,"Sentiment":label}).head(25),use_container_width=True,hide_index=True)
                sentiment_share=label.value_counts(normalize=True)
                st.caption(f"What stands out: {sentiment_share.index[0]} is the most common sentiment ({sentiment_share.iloc[0]:.1%}); average VADER score is {scores.mean():.3f} on a -1 to +1 scale. Review sample rows for context because automated sentiment can miss sarcasm and domain-specific language.")
                rating_candidates=[c for c in num if c!=col and df[c].nunique(dropna=True)>=2]
                if rating_candidates:
                    if st.button("Automatically choose the strongest rating match",key="auto_text_rating",help="Finds the numeric variable with the strongest Spearman relationship to sentiment."):
                        rating_scores=[]
                        for candidate in rating_candidates:
                            candidate_pairs=pd.DataFrame({"Score":scores,"Rating":df.loc[texts.index,candidate]}).dropna()
                            if len(candidate_pairs)>=3 and candidate_pairs["Rating"].nunique()>1 and candidate_pairs["Score"].nunique()>1:
                                rho_value,_=spearmanr(candidate_pairs["Rating"],candidate_pairs["Score"])
                                if np.isfinite(rho_value): rating_scores.append((abs(float(rho_value)),candidate))
                        if rating_scores:
                            st.session_state.text_analysis_rating=max(rating_scores)[1]
                    rating_col=st.selectbox("Optional numeric rating or score to compare with sentiment",rating_candidates,key="text_analysis_rating")
                    sentiment_pairs=pd.DataFrame({"Sentiment":scores,rating_col:df.loc[texts.index,rating_col]}).dropna()
                    if len(sentiment_pairs)>=3 and sentiment_pairs[rating_col].nunique()>1 and sentiment_pairs["Sentiment"].nunique()>1:
                        rho,pval=spearmanr(sentiment_pairs[rating_col],sentiment_pairs["Sentiment"])
                        m1,m2,m3=st.columns(3); m1.metric("Rating-sentiment Spearman ρ",f"{rho:.3f}"); m2.metric("p-value",f"{pval:.4g}"); m3.metric("Matched rows",f"{len(sentiment_pairs):,}")
                        st.info("What stands out: "+association_interpretation(rho,pval))
                        sentiment_pairs["Review"] = texts.loc[sentiment_pairs.index]
                        st.plotly_chart(px.box(sentiment_pairs,x=rating_col,y="Sentiment",points="outliers",template="data_lab",title="VADER sentiment by rating",color_discrete_sequence=CHART_COLORS),use_container_width=True)
                        sentiment_by_rating=sentiment_pairs.groupby(rating_col,dropna=False)["Sentiment"].median().dropna()
                        if not sentiment_by_rating.empty:
                            high_rating=sentiment_by_rating.idxmax()
                            low_rating=sentiment_by_rating.idxmin()
                            st.caption(f"What stands out: median sentiment is highest for {rating_col} = {high_rating} ({sentiment_by_rating.loc[high_rating]:.3f}) and lowest for {low_rating} ({sentiment_by_rating.loc[low_rating]:.3f}).")
                        rating_min,rating_max=sentiment_pairs[rating_col].min(),sentiment_pairs[rating_col].max()
                        low_sent=sentiment_pairs["Sentiment"]<=-.4; high_rating=sentiment_pairs[rating_col]>=rating_min+.75*(rating_max-rating_min)
                        high_sent=sentiment_pairs["Sentiment"]>=.4; low_rating=sentiment_pairs[rating_col]<=rating_min+.25*(rating_max-rating_min)
                        disagreements=sentiment_pairs.loc[(low_sent&high_rating)|(high_sent&low_rating)].sort_values("Sentiment")
                        if not disagreements.empty:
                            st.markdown("**Rating and sentiment disagreements**")
                            st.caption(f"Found {len(disagreements):,} reviews in opposite rating and sentiment extremes; these may merit manual review.")
                            st.dataframe(disagreements[[rating_col,"Sentiment","Review"]].head(30),use_container_width=True,hide_index=True)
                    elif len(sentiment_pairs)>=3:
                        st.info("A rating-sentiment correlation is unavailable because the selected rating or calculated sentiment score is constant.")
            except ImportError: st.warning("Install vaderSentiment to enable VADER scoring.")
        with t2:
            ngram=st.select_slider("Phrase length",options=[1,2,3],value=2,format_func=lambda n:{1:"Words",2:"2-word phrases",3:"3-word phrases"}[n],key="text_analysis_ngram")
            try:
                vec=CountVectorizer(stop_words="english",ngram_range=(ngram,ngram),max_features=20)
                mat=vec.fit_transform(texts); freq=np.asarray(mat.sum(axis=0)).ravel(); words=vec.get_feature_names_out(); pairs=sorted(zip(words,freq),key=lambda z:-z[1])[:15]
                if pairs:
                    phrase_frame=pd.DataFrame(pairs,columns=["Phrase","Count"]).sort_values("Count")
                    st.plotly_chart(px.bar(phrase_frame,x="Count",y="Phrase",orientation="h",color_discrete_sequence=CHART_COLORS),use_container_width=True)
                    top_phrase=phrase_frame.iloc[-1]
                    st.caption(f"What stands out: “{top_phrase['Phrase']}” is the most frequent selected {ngram}-gram ({int(top_phrase['Count']):,} occurrences). Repeated terms point to topics to investigate; frequency alone does not indicate positive or negative meaning.")
                else: st.info("No phrases found.")
            except ValueError: st.info("Not enough text to extract phrases.")
        with t3:
            token_pattern=r"[A-Za-z]+(?:'[A-Za-z]+)?"
            lengths=texts.str.findall(token_pattern).str.len()
            a,b,c=st.columns(3); a.metric("Non-empty text rows",f"{len(texts):,}"); b.metric("Mean words",f"{lengths.mean():.1f}" if len(lengths) else "—"); c.metric("Median words",f"{lengths.median():.1f}" if len(lengths) else "—")
            st.plotly_chart(px.histogram(pd.DataFrame({"Word count":lengths}),x="Word count",nbins=30,template="data_lab",title="Text length distribution",color_discrete_sequence=CHART_COLORS),use_container_width=True)
            if len(lengths):
                st.caption(f"What stands out: typical entry length is {lengths.median():.0f} words; {int((lengths>lengths.quantile(.95)).sum()):,} entries exceed the 95th-percentile length ({lengths.quantile(.95):.0f} words). Long entries may need a separate review if they contain richer feedback.")
            st.caption("Word counts use a simple alphabetic token rule; they are descriptive and do not remove or alter the source text.")
        with t4: st.dataframe(texts.rename("Text").to_frame(),use_container_width=True)
elif page=="Clustering":
    if len(num)<2: st.info("K-means needs at least two numeric variables.")
    else:
        if st.button("Automatically select clustering variables",key="auto_clustering_features",help="Keeps varied numeric fields and avoids highly redundant pairs when possible."):
            st.session_state.clustering_features=suggest_clustering_features(df,num,limit=5)
        features=st.multiselect("Variables for clustering",num,default=num[:min(3,len(num))],key="clustering_features"); k=st.slider("Number of clusters (k)",2,10,3,key="clustering_k")
        st.caption("Use the automatic selection as a starting set; add or remove fields above based on the customer dimensions you want to segment.")
        show_elbow=st.checkbox("Show elbow diagnostics for choosing k",value=True,key="clustering_show_elbow")
        if len(features)<2: st.info("Choose at least two variables.")
        else:
            arr=SimpleImputer(strategy="median").fit_transform(df[features]); scale=StandardScaler(); X=scale.fit_transform(arr)
            if len(df)>k:
                if show_elbow and len(df)>=3:
                    max_k=min(10,len(df)-1)
                    diagnostic=[]
                    for candidate_k in range(2,max_k+1):
                        candidate=KMeans(n_clusters=candidate_k,random_state=42,n_init=10).fit(X)
                        diagnostic.append({"k":candidate_k,"Within-cluster sum of squares":candidate.inertia_})
                    st.plotly_chart(px.line(pd.DataFrame(diagnostic),x="k",y="Within-cluster sum of squares",markers=True,template="data_lab",title="K-means elbow diagnostic",color_discrete_sequence=CHART_COLORS),use_container_width=True)
                    st.caption("What stands out: look for the bend where adding clusters produces smaller improvements in within-cluster variation. The elbow is a practical guide; compare nearby k values with silhouette score and cluster usefulness.")
                model=KMeans(n_clusters=k,random_state=42,n_init=10); labels=model.fit_predict(X)
                xidx,yidx=0,1
                result=df.copy(); result["Cluster"]=labels.astype(str)
                actual_cluster_count=len(set(labels))
                score=silhouette_score(X,labels,sample_size=min(2000,len(X)),random_state=42) if 1<actual_cluster_count<len(X) else None
                c1,c2=st.columns(2); c1.metric("Silhouette score",f"{score:.3f}" if score is not None else "—"); c2.metric("Features",len(features))
                cluster_counts=pd.Series(labels).value_counts().sort_index()
                largest_cluster=int(cluster_counts.max())
                silhouette_text="well separated" if score is not None and score>=0.5 else "somewhat separated" if score is not None and score>=0.25 else "overlapping or weakly separated" if score is not None else "not scorable because the result has fewer than two or as many clusters as rows"
                score_label=f"{score:.3f}" if score is not None else "unavailable"
                st.info(f"What stands out: the clusters are {silhouette_text} by silhouette score ({score_label}). The largest cluster contains {largest_cluster:,} of {len(labels):,} records ({largest_cluster/len(labels):.1%}). Review the profiles below to understand what distinguishes each segment.")
                st.plotly_chart(px.scatter(result,x=features[xidx],y=features[yidx],color="Cluster",template="data_lab",color_discrete_sequence=CHART_COLORS),use_container_width=True)
                st.caption(f"This plot shows cluster membership across {features[xidx]} and {features[yidx]} only. Separation here highlights visible differences on these two measures; the cluster model also uses all {len(features)} selected variables.")
                profile=result.groupby("Cluster")[features].agg(["count","mean","median"])
                st.markdown("#### Cluster profiles")
                st.dataframe(profile,use_container_width=True)
                standardized_profile=pd.DataFrame(X,columns=features).assign(Cluster=labels.astype(str)).groupby("Cluster")[features].mean().reset_index().melt(id_vars="Cluster",var_name="Feature",value_name="Mean standardized value")
                st.plotly_chart(px.bar(standardized_profile,x="Feature",y="Mean standardized value",color="Cluster",barmode="group",template="data_lab",title="Standardized cluster centers",color_discrete_sequence=CHART_COLORS),use_container_width=True)
                profile_spread=standardized_profile.groupby("Feature")["Mean standardized value"].agg(lambda values: values.max()-values.min()).sort_values(ascending=False)
                if not profile_spread.empty:
                    st.caption(f"What stands out: {profile_spread.index[0]} separates the cluster centers most on the standardized scale (range {profile_spread.iloc[0]:.2f}). Positive standardized centers are above the overall mean; negative centers are below it.")
                st.download_button("Download clustered data",result.to_csv(index=False),"clustered_data.csv","text/csv")
            else: st.warning("Choose fewer clusters than rows.")
elif page=="Regression":
    mode=st.radio("Model type",["Linear regression (OLS)","OLS variable selection","Logistic regression"],horizontal=True,key="regression_mode")
    binary_targets=[c for c in df.columns if df[c].nunique(dropna=True)==2]
    is_linear=mode.startswith("Linear") or mode=="OLS variable selection"
    target_options=num if is_linear else binary_targets
    if (is_linear and len(num)<2) or (mode.startswith("Logistic") and not binary_targets): st.info("Choose a numeric outcome for linear regression or a two-class outcome for logistic regression.")
    else:
        target=st.selectbox("Outcome variable",target_options,key=f"regression_target_{mode}")
        if is_linear:
            st.caption("Choose the outcome you want to predict first, then use Automatically suggest predictors. You can edit the suggested predictors afterward.")
        high_cardinality_text=[x for x in df.columns if is_text_column(df[x]) and df[x].nunique()>30]
        predictor_options=[c for c in df.columns if c!=target and c not in high_cardinality_text]
        default_predictors=predictor_options if mode=="OLS variable selection" else [c for c in num if c!=target][:min(2,len(num)-1)]
        if st.button("Automatically suggest predictors",key="auto_regression_predictors",help="Ranks candidate variables by their individual association with the outcome. You can add or remove any suggested variable below."):
            st.session_state[f"regression_predictors_{mode}_{target}"]=suggest_regression_predictors(df,target,predictor_options,limit=5)
        predictors=st.multiselect("Candidate predictors" if mode=="OLS variable selection" else "Predictors",predictor_options,default=default_predictors,key=f"regression_predictors_{mode}_{target}")
        if mode=="Linear regression (OLS)":
            st.caption("Add or remove predictors in the list above to change the fitted equation.")
        if predictors:
            clean=df[[target]+predictors].dropna()
            references={}
            low_card_numeric=[column for column in predictors if pd.api.types.is_numeric_dtype(clean[column]) and 1<clean[column].nunique()<=20]
            categorical_terms=st.multiselect("Treat numeric predictors as categories (optional)",low_card_numeric,key=f"regression_categorical_numeric_{mode}",help="Use this for coded groups such as 1/2/3. These predictors will be one-hot encoded instead of treated as continuous numbers.")
            categorical_predictors=[column for column in predictors if not pd.api.types.is_numeric_dtype(clean[column]) and clean[column].nunique()>1]+categorical_terms
            category_levels={column:sorted(clean[column].dropna().unique().tolist(),key=lambda value:str(value)) for column in categorical_predictors}
            if categorical_predictors:
                with st.expander("Categorical predictor settings",expanded=True):
                    st.caption("Choose the reference category for each categorical predictor. Coefficients for its other levels are interpreted relative to this category.")
                    for column in categorical_predictors:
                        levels=sorted(clean[column].dropna().unique().tolist(),key=lambda value:str(value))
                        references[column]=st.selectbox(f"Reference category for {column}",levels,index=0,key=f"regression_reference_{column}_{mode}")
            if mode=="OLS variable selection":
                selector_controls=st.columns(2)
                method=selector_controls[0].selectbox("Selection process",["Forward","Backward","Stepwise"],help="Stepwise selection can add and remove terms at each iteration.",key="regression_selection_method")
                criterion=selector_controls[1].selectbox("Selection criterion",["AIC","BIC"],help="The procedure adds or removes a whole predictor term when it improves the selected information criterion.",key="regression_selection_criterion")
                candidate_design=encode_predictors(clean,predictors,references,categorical_terms,category_levels)
                candidate_design=sm.add_constant(candidate_design,has_constant="add")
                st.caption(f"Selection uses {len(clean):,} complete cases for every candidate model so the AIC/BIC scores are comparable.")
                if len(clean)<=candidate_design.shape[1]:
                    st.warning("There are too few complete rows for this candidate set. Choose fewer predictors or provide more data.")
                else:
                    selected_terms,fit,selection_trace=select_ols_terms(clean,target,predictors,method,criterion,references,categorical_terms,category_levels)
                    m=st.columns(4); m[0].metric("Selected terms",len(selected_terms)); m[1].metric("R²",f"{fit.rsquared:.3f}"); m[2].metric("Adjusted R²",f"{fit.rsquared_adj:.3f}"); m[3].metric(criterion,f"{getattr(fit,criterion.lower()):.1f}")
                    st.markdown("#### Selected predictors")
                    st.write(", ".join(selected_terms) if selected_terms else "No predictor improved the intercept-only model under this criterion.")
                    st.markdown("#### Selection path")
                    st.dataframe(selection_trace.style.format({"AIC":"{:.2f}","BIC":"{:.2f}"}),use_container_width=True,hide_index=True)
                    st.markdown("#### Final OLS summary")
                    selected_coefficients=pd.DataFrame({"Coefficient":fit.params,"Std. error":fit.bse,"t":fit.tvalues,"p-value":fit.pvalues})
                    st.dataframe(selected_coefficients.style.format({"Coefficient":"{:.4g}","Std. error":"{:.4g}","t":"{:.4g}","p-value":"{:.4g}"}),use_container_width=True)
                    equation=f"{target} = {fit.params.get('const',0):.4g}"+"".join((" + " if value>=0 else " − ")+f"{abs(value):.4g} × {term}" for term,value in fit.params.items() if term!="const")
                    st.code(equation)
                    st.caption(f"What stands out: this {method.lower()} procedure selected terms to reduce {criterion}; the resulting model explains {fit.rsquared:.1%} of the in-sample variation (adjusted R² = {fit.rsquared_adj:.1%}). Selection can vary with the sample and candidate set.")
            elif mode.startswith("Linear"):
                model_predictors=list(predictors)
                model_categorical_terms=list(categorical_terms)
                X=sm.add_constant(encode_predictors(clean,model_predictors,references,model_categorical_terms,category_levels),has_constant="add"); y=clean[target]
                fit=sm.OLS(y,X).fit(); r2=fit.rsquared; adj=fit.rsquared_adj
                st.markdown("#### Optional holdout evaluation")
                st.caption("Estimate out-of-sample prediction quality by fitting on a training subset and scoring untouched test rows.")
                eval_on=st.checkbox("Evaluate on a test sample",value=False,key="regression_ols_holdout")
                if eval_on and len(clean)>=10:
                    split_cols=st.columns(2)
                    holdout_fraction=split_cols[0].slider("Test sample (%)",10,40,20,key="regression_ols_test_fraction")/100
                    holdout_seed=int(split_cols[1].number_input("Split random seed",min_value=0,max_value=100000,value=340,step=1,key="regression_ols_test_seed"))
                    train_index,test_index=train_test_split(clean.index,test_size=holdout_fraction,random_state=holdout_seed)
                    holdout_fit=sm.OLS(y.loc[train_index],X.loc[train_index]).fit()
                    holdout_pred=holdout_fit.predict(X.loc[test_index]); holdout_actual=y.loc[test_index]
                    holdout_rmse=float(np.sqrt(np.mean((holdout_actual-holdout_pred)**2)))
                    holdout_mae=float(np.mean(np.abs(holdout_actual-holdout_pred)))
                    holdout_r2=float(1-np.sum((holdout_actual-holdout_pred)**2)/np.sum((holdout_actual-holdout_actual.mean())**2)) if holdout_actual.nunique()>1 else np.nan
                    e1,e2,e3,e4=st.columns(4); e1.metric("Test RMSE",f"{holdout_rmse:.3f}"); e2.metric("Test MAE",f"{holdout_mae:.3f}"); e3.metric("Test R²",f"{holdout_r2:.3f}" if np.isfinite(holdout_r2) else "—"); e4.metric("Test rows",f"{len(test_index):,}")
                    holdout_frame=pd.DataFrame({"Actual":holdout_actual,"Predicted":holdout_pred,"Residual":holdout_actual-holdout_pred})
                    st.plotly_chart(px.scatter(holdout_frame,x="Actual",y="Predicted",template="data_lab",title="Held-out actual vs predicted").add_shape(type="line",x0=float(holdout_frame.Actual.min()),x1=float(holdout_frame.Actual.max()),y0=float(holdout_frame.Actual.min()),y1=float(holdout_frame.Actual.max()),line={"dash":"dash","color":PALETTE["mauve"]}),use_container_width=True)
                    st.caption(f"What stands out: the holdout model has R² = {holdout_r2:.3f} and MAE = {holdout_mae:.4g} on unseen rows. Points near the dashed diagonal indicate more accurate predictions; compare test R² with training R² ({r2:.3f}) to look for overfitting.")
                elif eval_on:
                    st.info("At least 10 complete rows are needed for holdout evaluation.")
                m=st.columns(4); m[0].metric("R²",f"{r2:.3f}"); m[1].metric("Adjusted R²",f"{adj:.3f}"); m[2].metric("AIC",f"{fit.aic:.1f}"); m[3].metric("BIC",f"{fit.bic:.1f}")
                st.markdown("#### Coefficients")
                coefficient_table=pd.DataFrame({"Coefficient":fit.params,"Std. error":fit.bse,"t":fit.tvalues,"p-value":fit.pvalues})
                st.dataframe(coefficient_table.style.format({"Coefficient":"{:.4g}","Std. error":"{:.4g}","t":"{:.4g}","p-value":"{:.4g}"}),use_container_width=True)
                equation=f"{target} = {fit.params.get('const',0):.4g}"
                for term,coefficient in fit.params.items():
                    if term=="const": continue
                    sign=" + " if coefficient>=0 else " − "
                    equation+=f"{sign}{abs(coefficient):.4g} × {term}"
                st.markdown("#### Fitted equation")
                st.code(equation)
                significant_terms=[term for term,pval in fit.pvalues.items() if term!="const" and pval<0.05]
                st.caption(f"What stands out: the model explains {r2:.1%} of the in-sample variation (adjusted R² = {adj:.1%}); {len(significant_terms)} predictor coefficient(s) have p < 0.05: {', '.join(significant_terms) if significant_terms else 'none'}. Coefficients describe conditional associations, holding the other included terms constant.")
                c1,c2=st.columns(2); c1.metric("RMSE",f"{np.sqrt(fit.mse_resid):.3f}"); c2.metric("Observations",f"{int(fit.nobs):,}")
                actual=pd.DataFrame({"Actual":y,"Fitted":fit.fittedvalues,"Residual":fit.resid})
                d1,d2=st.columns(2)
                d1.plotly_chart(px.scatter(actual,x="Actual",y="Fitted",template="data_lab",color_discrete_sequence=CHART_COLORS,title="Actual vs fitted values").add_shape(type="line",x0=float(actual["Actual"].min()),x1=float(actual["Actual"].max()),y0=float(actual["Actual"].min()),y1=float(actual["Actual"].max()),line={"dash":"dash","color":PALETTE["mauve"]}),use_container_width=True)
                d2.plotly_chart(px.scatter(actual,x="Fitted",y="Residual",template="data_lab",color_discrete_sequence=CHART_COLORS,title="Residuals vs fitted values").add_hline(y=0,line_dash="dash",line_color=PALETTE["mauve"]),use_container_width=True)
                st.caption("What stands out: fitted points close to the diagonal indicate smaller in-sample errors. Residuals should scatter around zero without a clear curve or widening fan; structure can signal nonlinearity or unequal error variance.")
                st.markdown("#### OLS model statistics")
                ols_stats=pd.DataFrame({"Metric":["R²","Adjusted R²","AIC","BIC","RMSE","F statistic","F-test p-value","Observations"],"Value":[r2,adj,fit.aic,fit.bic,np.sqrt(fit.mse_resid),fit.fvalue,fit.f_pvalue,int(fit.nobs)]}).set_index("Metric")
                st.dataframe(ols_stats.style.format(lambda value: f"{value:.4g}" if pd.notna(value) else "—"),use_container_width=True)
                st.markdown("#### Predict an outcome from the fitted model")
                st.caption("Enter values for the selected predictors. Categorical inputs use the same levels and reference categories as the fitted model.")
                with st.form("linear_model_prediction_form"):
                    prediction_values={}
                    prediction_columns=st.columns(max(1,min(3,len(model_predictors))))
                    for index,column in enumerate(model_predictors):
                        control=prediction_columns[index%len(prediction_columns)]
                        is_categorical=(not pd.api.types.is_numeric_dtype(clean[column])) or column in model_categorical_terms
                        if is_categorical:
                            levels=category_levels.get(column,sorted(clean[column].dropna().unique().tolist(),key=lambda value:str(value)))
                            default_level=references.get(column,levels[0])
                            prediction_values[column]=control.selectbox(column,levels,index=levels.index(default_level),format_func=str,key=f"regression_prediction_{column}")
                        else:
                            numeric_values=pd.to_numeric(clean[column],errors="coerce")
                            numeric_values=numeric_values[np.isfinite(numeric_values)]
                            default_value=float(numeric_values.median()) if len(numeric_values) else 0.0
                            step=max(abs(default_value)*0.01,0.01)
                            prediction_values[column]=control.number_input(column,value=default_value,step=step,format="%.6g",key=f"regression_prediction_{column}")
                    calculate_prediction=st.form_submit_button("Calculate predicted outcome",type="primary")
                if calculate_prediction:
                    prediction_row=pd.DataFrame([prediction_values])
                    prediction_design=encode_predictors(prediction_row,model_predictors,references,model_categorical_terms,category_levels)
                    prediction_design=sm.add_constant(prediction_design,has_constant="add").reindex(columns=X.columns,fill_value=0)
                    predicted=fit.get_prediction(prediction_design).summary_frame(alpha=0.05).iloc[0]
                    prediction_metric,confidence_metric,individual_metric=st.columns(3)
                    prediction_metric.metric("Predicted "+target,f"{predicted['mean']:.4f}")
                    confidence_metric.metric("95% confidence interval",f"{predicted['mean_ci_lower']:.4f} to {predicted['mean_ci_upper']:.4f}")
                    individual_metric.metric("95% prediction interval",f"{predicted['obs_ci_lower']:.4f} to {predicted['obs_ci_upper']:.4f}")
                    st.dataframe(pd.DataFrame([prediction_values]),use_container_width=True,hide_index=True)
            else:
                if clean[target].nunique()!=2: st.warning("Choose a binary outcome with exactly two classes.")
                else:
                    X=encode_predictors(clean,predictors,references,categorical_terms,category_levels); y=clean[target]
                    strat=y if y.value_counts().min()>=2 else None
                    if len(y)>5:
                        split_controls=st.columns(2)
                        test_fraction=split_controls[0].slider("Test sample (%)",10,40,20,help="The model is trained only on the training portion. Metrics and ROC use held-out test rows.",key="regression_logit_test_fraction")/100
                        seed=int(split_controls[1].number_input("Random seed",min_value=0,max_value=100000,value=340,step=1,key="regression_logit_seed"))
                        Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=test_fraction,random_state=seed,stratify=strat)
                        if ytr.nunique()!=2 or yte.nunique()!=2:
                            st.warning("The split needs both outcome classes in training and testing. Increase the data size or change the test percentage.")
                        else:
                            scaler=StandardScaler(); Xtr=scaler.fit_transform(Xtr); Xte=scaler.transform(Xte)
                            model=LogisticRegression(max_iter=1000).fit(Xtr,ytr)
                            class_values=model.classes_.tolist()
                            positive_class=st.selectbox("Positive class",class_values,index=1,format_func=str,help="This is the class evaluated by sensitivity, false-positive rate, and ROC/AUC.",key=f"regression_positive_class_{target}")
                            negative_class=next(value for value in class_values if value!=positive_class)
                            probability_index=class_values.index(positive_class)
                            test_probability=model.predict_proba(Xte)[:,probability_index]
                            cutoff_mode=st.radio("Classification threshold",["0.50","Training positive-class share","Custom"],horizontal=True,key="regression_cutoff_mode")
                            if cutoff_mode=="Training positive-class share": cutoff=float((ytr==positive_class).mean())
                            elif cutoff_mode=="Custom": cutoff=st.slider("Probability cutoff",0.01,0.99,0.50,0.01,key="regression_custom_cutoff")
                            else: cutoff=0.50
                            fp_cost=st.number_input("Cost per false positive",min_value=0.0,value=1.0,step=1.0,key="regression_false_positive_cost")
                            fn_cost=st.number_input("Cost per false negative",min_value=0.0,value=5.0,step=1.0,key="regression_false_negative_cost")
                            pred=np.where(test_probability>=cutoff,positive_class,negative_class)
                            cm=confusion_matrix(yte,pred,labels=[negative_class,positive_class])
                            tn,fp,fn,tp=cm.ravel()
                            accuracy=(tp+tn)/len(yte)
                            false_positive_total_cost=fp_cost*fp
                            false_negative_total_cost=fn_cost*fn
                            total_classification_cost=false_positive_total_cost+false_negative_total_cost
                            metrics={"Accuracy":accuracy,"Misclassification rate":(fp+fn)/len(yte),"True positive rate (sensitivity)":tp/(tp+fn) if tp+fn else np.nan,"False positive rate":fp/(fp+tn) if fp+tn else np.nan,"True negative rate (specificity)":tn/(tn+fp) if tn+fp else np.nan,"False negative rate":fn/(tp+fn) if tp+fn else np.nan,"Total false positive cost":false_positive_total_cost,"Total false negative cost":false_negative_total_cost,"Total classification cost":total_classification_cost}
                            m=st.columns(4); m[0].metric("Test accuracy",f"{accuracy:.3f}"); m[1].metric("Misclassification rate",f"{metrics['Misclassification rate']:.3f}"); m[2].metric("Test rows",len(yte)); m[3].metric("Cutoff",f"{cutoff:.3f}")
                            st.markdown("#### Test-set confusion matrix")
                            st.dataframe(pd.DataFrame(cm,index=[f"Actual {negative_class}",f"Actual {positive_class}"],columns=[f"Predicted {negative_class}",f"Predicted {positive_class}"]),use_container_width=True)
                            st.markdown("#### Classification rates")
                            st.dataframe(pd.Series(metrics,name="Holdout results").to_frame().style.format("{:.4f}"),use_container_width=True)
                            st.info(f"What stands out: sensitivity is {metrics['True positive rate (sensitivity)']:.1%} and specificity is {metrics['True negative rate (specificity)']:.1%} for the selected positive class. Estimated false-positive cost is {false_positive_total_cost:.4g}, false-negative cost is {false_negative_total_cost:.4g}, and total cost is {total_classification_cost:.4g} using your per-error cost inputs.")
                            fpr,tpr,_=roc_curve((yte==positive_class).astype(int),test_probability)
                            auc_value=roc_auc_score((yte==positive_class).astype(int),test_probability)
                            roc_frame=pd.DataFrame({"False positive rate":fpr,"True positive rate":tpr})
                            roc_fig=px.line(roc_frame,x="False positive rate",y="True positive rate",template="data_lab",title=f"ROC curve for positive class {positive_class} (test set)",color_discrete_sequence=CHART_COLORS)
                            roc_fig.add_shape(type="line",x0=0,y0=0,x1=1,y1=1,line={"dash":"dash","color":PALETTE["mauve"]})
                            roc_column,auc_column=st.columns([3,1])
                            roc_column.plotly_chart(roc_fig,use_container_width=True)
                            auc_column.metric("Test AUC",f"{auc_value:.4f}")
                            auc_quality="stronger than chance" if auc_value>=0.8 else "modest separation" if auc_value>=0.7 else "limited separation" if auc_value>=0.6 else "near chance ranking"
                            auc_column.caption(f"AUC = {auc_value:.3f} indicates {auc_quality}. AUC summarizes ranking across thresholds; it does not confirm that probabilities are calibrated.")
                            coefficients=model.coef_[0] if positive_class==model.classes_[1] else -model.coef_[0]
                            st.markdown(f"#### Coefficients for positive class {positive_class}")
                            logit_coefficients=pd.DataFrame({"Feature":X.columns,"Coefficient":coefficients,"Odds ratio":np.exp(np.clip(coefficients,-700,700))}).sort_values("Coefficient",key=abs,ascending=False)
                            st.dataframe(logit_coefficients,use_container_width=True,hide_index=True)
                            if not logit_coefficients.empty:
                                top_feature=logit_coefficients.iloc[0]
                                direction="higher" if top_feature["Coefficient"]>0 else "lower"
                                st.caption(f"What stands out: {top_feature['Feature']} has the largest absolute coefficient; a one-unit increase is associated with {direction} odds of the selected positive class (odds ratio {top_feature['Odds ratio']:.3g}), holding other modeled features constant. Numeric predictors were standardized, so their odds ratios are per standard deviation.")
                    else: st.warning("Provide more rows to fit logistic regression.")
        else: st.info("Select at least one predictor.")
    st.caption("OLS variable selection supports forward, backward, and bidirectional stepwise procedures using AIC or BIC. Logistic regression reports holdout classification rates, costs, ROC, and AUC.")

elif page=="AI assistant":
    st.markdown('<div class="panel-title">Your analysis copilot</div><div class="panel-note">Ask questions about your dataset, statistics, or next steps.</div><br>',unsafe_allow_html=True)
    try:
        configured_api_key=st.secrets.get("OPENAI_API_KEY")
        configured_model=st.secrets.get("OPENAI_MODEL")
    except Exception:
        configured_api_key=None
        configured_model=None
    api_key=os.getenv("OPENAI_API_KEY") or configured_api_key
    model_name=os.getenv("OPENAI_MODEL") or configured_model or "gpt-4.1-mini"
    has_key=bool(api_key)
    if not has_key: st.info("Add an OPENAI_API_KEY environment variable to enable live AI answers. The rest of the toolbox works without it.")
    question=st.text_area("Question",placeholder="What patterns should I look for in this dataset?",height=100)
    if st.button("Ask assistant",type="primary"):
        if not question.strip(): st.warning("Enter a question first.")
        elif not has_key: st.error("The assistant is not connected yet. Set OPENAI_API_KEY and restart the app.")
        else:
            try:
                from openai import OpenAI
                with st.spinner("Thinking…"):
                    schema=df.dtypes.astype(str).to_dict(); sample=df.head(8).to_csv(index=False)
                    answer=OpenAI(api_key=api_key).responses.create(model=model_name,input=f"You are a concise data analysis assistant. Dataset has {len(df)} rows. Schema: {schema}. Sample rows:\n{sample}\n\nUser question: {question}")
                st.markdown(answer.output_text)
            except Exception as e: st.error(f"Could not reach the assistant: {e}")
    st.markdown("#### Dataset context"); st.caption(f"{len(df):,} rows · {len(df.columns)} columns · Fields: {', '.join(df.columns)}")

if page in WORKSPACE_SECTIONS:
    st.divider()
    save_col,reset_col,note_col=st.columns([1,1,2])
    section_slug=re.sub(r"[^a-z0-9]+","_",page.lower()).strip("_")
    if save_col.button("Save this section",key=f"workspace_save_{section_slug}",type="primary",help="Save this section's selections for this browser session."):
        save_section_controls(page)
        st.session_state.workspace_notice=(page,"saved")
    if reset_col.button("Reset this section",key=f"workspace_reset_{section_slug}",help="Clear this section's saved selections and return its controls to defaults. Other sections are kept."):
        st.session_state.workspace_pending_reset=page
        st.rerun()
    notice=st.session_state.get("workspace_notice")
    if notice and notice[0]==page:
        if notice[1]=="saved": st.success(f"{page} selections saved for this session.")
        else: st.info(f"{page} selections reset. Saved settings in other sections are unchanged.")
        st.session_state.workspace_notice=None
    elif page in st.session_state.get("workspace_section_saves",{}):
        note_col.caption("This section has saved settings for the current dataset. Its output is recalculated from those settings when you return.")
    else:
        note_col.caption("Save selections for this section only. Settings are kept for this browser session; outputs recalculate when you return.")
