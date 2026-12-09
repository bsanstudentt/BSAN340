from __future__ import annotations

import io
import hashlib
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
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

st.set_page_config(page_title="Data Lab", page_icon="◈", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');
:root{--ink:#17251f;--muted:#6e7a73;--line:#e6ebe6;--paper:#f7f9f6;--green:#237c58;--lime:#c9f06d}
html,body,[class*="css"]{font-family:'Manrope',sans-serif;color:var(--ink)}
/* Keep viewers on the configured light theme and hide Streamlit's theme menu. */
div[data-testid="stToolbar"]{display:none!important}
.stApp{background:var(--paper)} .block-container{padding-top:2rem;max-width:1440px}
[data-testid="stSidebar"]{background:#fff;border-right:1px solid var(--line)}
[data-testid="stSidebar"] .block-container{padding-top:1.6rem}
.brand{font-weight:800;font-size:1.25rem;letter-spacing:-.04em;margin-bottom:1.7rem}
.brand span{color:var(--green)} .eyebrow{font:500 .68rem 'DM Mono';letter-spacing:.13em;text-transform:uppercase;color:var(--green)}
h1{font-weight:800!important;letter-spacing:-.055em!important;font-size:2.45rem!important;margin:.25rem 0 .35rem!important}
.sub{color:var(--muted);font-size:.95rem;margin-bottom:1.6rem}
.panel{background:white;border:1px solid var(--line);border-radius:14px;padding:20px 22px;margin-bottom:14px}
.panel-title{font-size:.9rem;font-weight:700;margin-bottom:.2rem}.panel-note{color:var(--muted);font-size:.78rem}
[data-testid="stMetric"]{background:#fff;border:1px solid var(--line);border-radius:12px;padding:16px 18px}
[data-testid="stMetricLabel"]{color:var(--muted)} [data-testid="stMetricValue"]{font-weight:800;letter-spacing:-.04em}
.stButton>button{border-radius:8px;font-weight:700;border:1px solid var(--line)}
div[data-testid="stFileUploader"]{background:#fff;border:1px dashed #b9c9bf;border-radius:12px;padding:10px}
code{font-family:'DM Mono'}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def demo_data():
    example_path=Path(__file__).parent/"data"/"spotify_data_clean.csv"
    if example_path.exists():
        return pd.read_csv(example_path)
    rng=np.random.default_rng(12); n=260
    spend=rng.normal(48,17,n).clip(5,100); visits=rng.poisson(5,n)+1
    segment=rng.choice(["Core","New","Returning"],n,p=[.42,.28,.30])
    score=(12+1.18*spend+3.4*visits+np.where(segment=="Returning",12,0)+rng.normal(0,15,n)).clip(0)
    churn=(rng.random(n)<(1/(1+np.exp(-(-2.5+.035*(55-spend)-.15*visits))))).astype(int)
    comments=rng.choice(["Love how easy this is to use", "The support team was really helpful", "It works but setup was confusing", "Fast delivery and great quality", "Not worth the price, disappointed", "Super happy with my purchase", "Average experience, nothing special", "The app keeps crashing and support was slow"],n)
    return pd.DataFrame({"customer_segment":segment,"marketing_spend":spend.round(1),"site_visits":visits,"satisfaction_score":score.round(1),"churned":churn,"customer_comment":comments})

def credit_default_sample():
    example_path=Path(__file__).parent/"data"/"credit_default.csv"
    if not example_path.exists():
        raise FileNotFoundError("The credit-default example file is missing from data/credit_default.csv.")
    return pd.read_csv(example_path)

def replace_source_data(frame, signature):
    st.session_state.source_data=frame.copy()
    st.session_state.data_signature=signature
    st.session_state.active_columns=frame.columns.tolist()
    st.session_state.missing_action="Keep missing values"

def get_data():
    if "source_data" not in st.session_state:
        replace_source_data(demo_data(), "sample")
    source=st.session_state.source_data
    selected=[column for column in st.session_state.get("active_columns",source.columns.tolist()) if column in source.columns]
    data=source.loc[:,selected].copy()
    action=st.session_state.get("missing_action","Keep missing values")
    if action=="Drop rows with empty cells":
        data=data.dropna(axis=0,how="any")
    elif action in ("Fill numeric gaps with mean","Fill numeric gaps with median"):
        numeric=data.select_dtypes(include=np.number).columns
        if len(numeric):
            values=data[numeric].mean() if action.endswith("mean") else data[numeric].median()
            data.loc[:,numeric]=data[numeric].fillna(values)
    return data

def fit_ols_terms(model_data, outcome, terms):
    if terms:
        design=pd.get_dummies(model_data[terms],drop_first=True,dtype=float)
        design=sm.add_constant(design,has_constant="add")
    else:
        design=pd.DataFrame({"const":np.ones(len(model_data))},index=model_data.index)
    return sm.OLS(model_data[outcome],design).fit()

def select_ols_terms(model_data, outcome, candidates, method, criterion):
    """Select whole source columns by minimizing AIC or BIC on fixed complete cases."""
    score_name=criterion.lower()
    selected=list(candidates) if method=="Backward" else []
    remaining=[term for term in candidates if term not in selected]
    current_fit=fit_ols_terms(model_data,outcome,selected)
    current_score=float(getattr(current_fit,score_name))
    trace=[{"Step":0,"Action":"Start","Term":"All candidate terms" if method=="Backward" else "Intercept only","AIC":current_fit.aic,"BIC":current_fit.bic}]
    step=0

    def best_candidate(terms, operation):
        tested=[]
        for term in terms:
            trial=(selected+[term]) if operation=="Add" else [item for item in selected if item!=term]
            fit=fit_ols_terms(model_data,outcome,trial)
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

def render_credit_default_workflow(frame):
    """Reproduce the notebook's split, two GLMs, classification, and ROC workflow."""
    outcome_source="default payment next month"
    required=[outcome_source,"LIMIT_BAL","BILL_AMT1","PAY_0"]
    source_frame=st.session_state.get("source_data",frame)
    active_columns=st.session_state.get("active_columns",source_frame.columns.tolist())
    missing=[column for column in required if column not in source_frame.columns or column not in active_columns]
    if missing:
        st.info("Load the Credit default example and activate these required fields in Overview: " + ", ".join(missing) + ".")
        return

    credit=source_frame[required].copy().rename(columns={outcome_source:"Default"})
    for column in credit.columns:
        credit[column]=pd.to_numeric(credit[column],errors="coerce")
    original_rows=len(credit)
    credit=credit.dropna().copy()
    credit["credit_limit_10k"]=credit["LIMIT_BAL"]/10000
    credit["bill_amount_10k"]=credit["BILL_AMT1"]/10000
    credit["payment_delay"]=pd.cut(
        credit["PAY_0"],bins=[-np.inf,0,1,np.inf],
        labels=["No recorded delay","1 month","2+ months"],ordered=False,
    )
    if credit["Default"].nunique()!=2 or set(credit["Default"].dropna().unique())!={0,1}:
        st.error("The default outcome must contain both classes coded 0 and 1.")
        return
    if credit["payment_delay"].isna().any():
        st.error("Some PAY_0 values could not be grouped into payment-delay categories.")
        return
    if credit["payment_delay"].nunique()<2:
        st.error("At least two payment-delay categories are needed to fit Model 2.")
        return

    with st.expander("Notebook data preparation",expanded=False):
        st.write("The workflow uses Default, LIMIT_BAL, BILL_AMT1, and PAY_0; removes incomplete records; scales the two monetary predictors to NT$10,000 units; and groups PAY_0 into no recorded delay, 1 month, or 2+ months.")
        st.dataframe(pd.DataFrame({"Field":required,"Missing before cleaning":[int(source_frame[c].isna().sum()) for c in required],"Rows used after numeric conversion and complete-case filtering":[len(credit)]*len(required)}),use_container_width=True,hide_index=True)
        st.caption("This notebook workflow starts from the raw source and applies its own complete-case filter, independent of the Overview page's imputation setting.")

    controls=st.columns(2)
    test_fraction=controls[0].slider("Testing sample (%)",10,40,20,help="The notebook uses 20% for testing.")/100
    random_seed=int(controls[1].number_input("Random seed",min_value=0,max_value=100000,value=340,step=1,help="The notebook uses seed 340."))
    if len(credit)<10 or credit["Default"].value_counts().min()<2:
        st.warning("There are too few rows in one of the outcome classes for a stratified train/test split.")
        return
    try:
        train,test=train_test_split(credit,test_size=test_fraction,random_state=random_seed,stratify=credit["Default"])
        model1=smf.glm("Default ~ credit_limit_10k + bill_amount_10k",data=train,family=sm.families.Binomial()).fit()
        model2=smf.glm("Default ~ credit_limit_10k + bill_amount_10k + payment_delay",data=train,family=sm.families.Binomial()).fit()
    except Exception as error:
        st.error(f"The notebook workflow could not fit the models: {error}")
        return

    st.markdown("#### Training and testing samples")
    split_table=pd.DataFrame({"Sample":["Training","Testing"],"Customers":[len(train),len(test)],"Default share":[train["Default"].mean(),test["Default"].mean()]})
    st.dataframe(split_table.style.format({"Default share":"{:.4f}"}),use_container_width=True,hide_index=True)

    st.markdown("#### Training data summaries")
    counts=train["Default"].value_counts().sort_index().rename("Customers").to_frame()
    counts["Share"]=counts["Customers"]/len(train)
    counts.index.name="Default"
    delay=train.groupby("payment_delay",observed=True)["Default"].agg(["count","mean"]).rename(columns={"count":"Customers","mean":"Default share"})
    summary_left,summary_right=st.columns(2)
    summary_left.dataframe(counts.style.format({"Share":"{:.4f}"}),use_container_width=True)
    summary_right.dataframe(train.groupby("Default")[["credit_limit_10k","bill_amount_10k"]].agg(["mean","median"]).style.format("{:.4f}"),use_container_width=True)
    st.dataframe(delay.style.format({"Default share":"{:.4f}"}),use_container_width=True)
    delay_plot=delay.reset_index()
    delay_plot["Default share (%)"]=delay_plot["Default share"]*100
    st.plotly_chart(px.bar(delay_plot,x="payment_delay",y="Default share (%)",labels={"payment_delay":"Recorded payment delay"},title="Training default percentage by payment-delay category",template="plotly_white",color_discrete_sequence=["#237c58"]),use_container_width=True)

    st.markdown("#### Logistic model comparison")
    fits=[("Model 1: Credit limit and bill",model1),("Model 2: Add delay categories",model2)]
    fit_rows=[]
    for name,fit in fits:
        fit_rows.append({"Model":name,"Residual deviance":fit.deviance,"Residual df":fit.df_resid,"Mean residual deviance":fit.deviance/fit.df_resid,"AIC":fit.aic,"BIC":-2*fit.llf+np.log(fit.nobs)*len(fit.params)})
    st.dataframe(pd.DataFrame(fit_rows).set_index("Model").style.format("{:.4f}"),use_container_width=True)
    model_tabs=st.tabs(["Model 1 summary","Model 2 summary"])
    with model_tabs[0]: st.code(model1.summary().as_text(),language="text")
    with model_tabs[1]: st.code(model2.summary().as_text(),language="text")

    training_cutoff=float(train["Default"].mean())
    cutoff_choice=st.radio("Classification cutoff",["Training default share (notebook)","Choose a cutoff"],horizontal=True)
    cutoff=training_cutoff if cutoff_choice.startswith("Training") else st.slider("Probability cutoff",0.01,0.99,0.50,0.01)
    st.caption(f"Cutoff used: {cutoff:.4f} ({cutoff:.2%}). The notebook uses the training sample default share.")
    fp_cost=st.number_input("Cost per false positive",min_value=0.0,value=1.0,step=1.0)
    fn_cost=st.number_input("Cost per false negative",min_value=0.0,value=5.0,step=1.0)

    test_probability=model2.predict(test)
    test_prediction=(test_probability>=cutoff).astype(int)
    matrix=confusion_matrix(test["Default"],test_prediction,labels=[1,0])
    tp,fn,fp,tn=matrix.ravel()
    st.markdown("#### Test-set classification rates (Model 2)")
    st.dataframe(pd.DataFrame(matrix,index=["Actual 1 (default)","Actual 0 (no default)"],columns=["Predicted 1","Predicted 0"]),use_container_width=True)
    denominator=len(test)
    metrics={"Accuracy":(tp+tn)/denominator,"Misclassification rate":(fp+fn)/denominator,"True positive rate (sensitivity)":tp/(tp+fn) if tp+fn else np.nan,"False positive rate":fp/(fp+tn) if fp+tn else np.nan,"True negative rate (specificity)":tn/(fp+tn) if fp+tn else np.nan,"False negative rate":fn/(tp+fn) if tp+fn else np.nan,"Total cost":fp_cost*fp+fn_cost*fn}
    st.dataframe(pd.Series(metrics,name="Model 2 testing results").to_frame().style.format("{:.4f}"),use_container_width=True)

    st.markdown("#### Test-set ROC curves and AUC")
    roc_tables=[]
    auc_values=[]
    for name,fit in fits:
        probabilities=fit.predict(test)
        fpr,tpr,_=roc_curve(test["Default"],probabilities)
        auc_value=roc_auc_score(test["Default"],probabilities)
        auc_values.append({"Model":name,"Testing AUC":auc_value})
        roc_tables.append(pd.DataFrame({"False positive rate":fpr,"True positive rate":tpr,"Model":name}))
    roc_frame=pd.concat(roc_tables,ignore_index=True)
    fig=px.line(roc_frame,x="False positive rate",y="True positive rate",color="Model",title="ROC curve comparison (testing set)",template="plotly_white",color_discrete_sequence=["#5473a8","#237c58"])
    fig.add_shape(type="line",x0=0,y0=0,x1=1,y1=1,line={"dash":"dash","color":"#98a59d"})
    st.plotly_chart(fig,use_container_width=True)
    st.dataframe(pd.DataFrame(auc_values).set_index("Model").style.format("{:.4f}"),use_container_width=True)

    profiles=pd.DataFrame({"credit_limit_10k":[10,10,10],"bill_amount_10k":[5,5,5],"payment_delay":["No recorded delay","1 month","2+ months"]})
    profiles["Default probability"]=model2.predict(profiles)
    profiles["Predicted class"]=(profiles["Default probability"]>=training_cutoff).astype(int)
    st.markdown("#### Notebook example customer profiles")
    st.caption(f"Profile classes use the notebook training-share cutoff ({training_cutoff:.4f}).")
    st.dataframe(profiles.style.format({"Default probability":"{:.4f}"}),use_container_width=True,hide_index=True)

with st.sidebar:
    st.markdown('<div class="brand">◈ <span>data</span>lab</div>',unsafe_allow_html=True)
    st.markdown('<div class="eyebrow">WORKSPACE</div>',unsafe_allow_html=True)
    page=st.radio("Navigate",["Overview","Explore","Visualize","Text analysis","Clustering","Regression","AI assistant"],label_visibility="collapsed")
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
    if st.button("↻  Load Spotify sample dataset",use_container_width=True):
        replace_source_data(demo_data(),"sample")
        st.session_state.ignore_upload_signature=hashlib.sha256(up.getvalue()).hexdigest() if up else None
        st.session_state.upload_message="Loaded the sample dataset"
        st.rerun()
    if st.button("Load credit default example dataset",use_container_width=True):
        try:
            replace_source_data(credit_default_sample(),"credit_default")
            st.session_state.ignore_upload_signature=hashlib.sha256(up.getvalue()).hexdigest() if up else None
            st.session_state.upload_message="Loaded the credit default sample dataset"
            st.rerun()
        except Exception as error:
            st.error(f"Could not load the credit default example: {error}")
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
        st.plotly_chart(px.pie(typ,names="Type",values="Columns",hole=.68,color_discrete_sequence=["#237c58","#c9f06d","#b9c9bf"]),use_container_width=True)
    st.markdown('<div class="panel-title">Data quality</div><div class="panel-note">Missing values and uniqueness by column</div>',unsafe_allow_html=True)
    quality=pd.DataFrame({"Column":df.columns,"Type":[str(x) for x in df.dtypes],"Missing":df.isna().sum().values,"Missing %":(df.isna().mean()*100).round(1).values,"Unique":df.nunique().values})
    st.dataframe(quality,use_container_width=True,hide_index=True)
elif page=="Explore":
    if not num: st.info("Upload a dataset with numeric columns to explore distributions.")
    else:
        controls=st.columns(2)
        x=controls[0].selectbox("Variable to analyze",num)
        compare_options=[column for column in num if column!=x]
        y=controls[1].selectbox("Compare with",compare_options) if compare_options else None
        view=st.radio("Explore view",["Distribution","Relationships","Summary"],horizontal=True)
        st.markdown("#### Results")
        if view=="Distribution":
            st.plotly_chart(px.histogram(df,x=x,marginal="box",color_discrete_sequence=["#237c58"],template="plotly_white",title=f"Distribution of {x}"),use_container_width=True)
        elif view=="Relationships":
            if y is None:
                st.info("Choose at least two active numeric variables to view their relationship.")
            else:
                color_options=[column for column in cats if df[column].nunique(dropna=True)<=20]
                color_by=st.selectbox("Color by (optional)",["None"]+color_options)
                fig=px.scatter(df,x=x,y=y,color=color_by if color_by!="None" else None,trendline="ols",template="plotly_white",color_discrete_sequence=["#237c58","#a0c83c","#5473a8"],title=f"{y} compared with {x}")
                st.plotly_chart(fig,use_container_width=True)
        else:
            selected=[x]+([y] if y else [])
            selected_summary=df[selected].describe().T.rename(columns={"count":"Count","mean":"Mean","std":"Std. dev.","min":"Minimum","25%":"25th pct.","50%":"Median","75%":"75th pct.","max":"Maximum"})
            selected_summary.insert(1,"Missing",df[selected].isna().sum())
            selected_summary.insert(2,"Missing %",(df[selected].isna().mean()*100).round(1))
            st.markdown("**Selected variable summary**")
            st.dataframe(selected_summary.style.format(precision=2),use_container_width=True)
            if y:
                complete_pairs=df[[x,y]].dropna()
                correlation=complete_pairs[x].corr(complete_pairs[y]) if len(complete_pairs)>1 else np.nan
                metric=st.columns(2)
                metric[0].metric("Pearson correlation",f"{correlation:.3f}" if pd.notna(correlation) else "Not enough complete pairs")
                metric[1].metric("Complete pairs",f"{len(complete_pairs):,}")
            st.markdown("**All active numeric variables**")
            st.dataframe(df[num].describe().T,use_container_width=True)
elif page=="Visualize":
    st.markdown('<div class="panel-title">Chart builder</div><div class="panel-note">Choose a chart or let the app suggest a useful starting point from your columns.</div><br>',unsafe_allow_html=True)
    chart_options=["Auto suggestion","Distribution · histogram","Compare · box plot","Relationship · scatter plot","Category · bar chart","Correlation · heatmap"]
    chart=st.selectbox("Visualization",chart_options,label_visibility="collapsed")
    if chart=="Auto suggestion":
        if len(num)>=2: chart="Relationship · scatter plot"
        elif len(num)==1: chart="Distribution · histogram"
        elif cats: chart="Category · bar chart"
        else: chart="Summary tables"
        st.caption(f"Suggested: {chart.lower()} based on the available column types.")
    if chart in ["Distribution · histogram","Compare · box plot"]:
        if not num: st.info("Add a numeric column to make a distribution chart.")
        else:
            x=st.selectbox("Numeric variable",num)
            group_options=["None"]+cats
            group=st.selectbox("Split by category (optional)",group_options)
            if chart.startswith("Distribution"):
                fig=px.histogram(df,x=x,color=group if group!="None" else None,marginal="box",template="plotly_white",color_discrete_sequence=["#237c58","#a0c83c","#5473a8"])
            else:
                fig=px.box(df,x=group if group!="None" else None,y=x,color=group if group!="None" else None,points="outliers",template="plotly_white",color_discrete_sequence=["#237c58","#a0c83c","#5473a8"])
            st.plotly_chart(fig,use_container_width=True)
    elif chart=="Relationship · scatter plot":
        if len(num)<2: st.info("Choose at least two numeric columns to visualize a relationship.")
        else:
            x=st.selectbox("X axis",num); y=st.selectbox("Y axis",[v for v in num if v!=x]); color=st.selectbox("Color by (optional)",["None"]+cats)
            fitline=st.checkbox("Add linear trend line",value=True)
            st.plotly_chart(px.scatter(df,x=x,y=y,color=color if color!="None" else None,trendline="ols" if fitline else None,template="plotly_white",color_discrete_sequence=["#237c58","#a0c83c","#5473a8"]),use_container_width=True)
    elif chart=="Category · bar chart":
        if not cats: st.info("Add a categorical column to make a frequency chart.")
        else:
            category=st.selectbox("Category",cats); metric=st.selectbox("Measure",["Count"]+num)
            if metric=="Count": summary=df[category].fillna("(missing)").value_counts().head(30).rename_axis(category).reset_index(name="Count")
            else: summary=df.groupby(category,dropna=False)[metric].mean().sort_values(ascending=False).head(30).rename("Mean").reset_index()
            value="Count" if metric=="Count" else "Mean"
            st.plotly_chart(px.bar(summary.sort_values(value),x=value,y=category,orientation="h",template="plotly_white",color_discrete_sequence=["#237c58"]),use_container_width=True)
            st.dataframe(summary,use_container_width=True,hide_index=True)
    elif chart=="Correlation · heatmap":
        if len(num)<2: st.info("Add at least two numeric variables to calculate correlations.")
        else:
            method=st.selectbox("Correlation method",["pearson","spearman","kendall"])
            corr=df[num].corr(method=method)
            st.plotly_chart(px.imshow(corr,text_auto=".2f",zmin=-1,zmax=1,color_continuous_scale="RdYlGn",aspect="auto",template="plotly_white",labels={"color":"Correlation"}),use_container_width=True)
            st.dataframe(corr.style.format("{:.3f}"),use_container_width=True)
    else:
        st.info("This dataset has no numeric or categorical fields available for a chart. Summary tables are below.")
    st.markdown("#### Summary statistics")
    if num:
        numeric_summary=df[num].describe().T.rename(columns={"count":"Count","mean":"Mean","std":"Std. dev.","min":"Minimum","25%":"25th pct.","50%":"Median","75%":"75th pct.","max":"Maximum"})
        numeric_summary.insert(1,"Missing",df[num].isna().sum())
        numeric_summary.insert(2,"Missing %",(df[num].isna().mean()*100).round(1))
        st.dataframe(numeric_summary.style.format(precision=2),use_container_width=True)
    if cats:
        categorical_summary=pd.DataFrame({"Type":df[cats].dtypes.astype(str),"Count":df[cats].count(),"Missing":df[cats].isna().sum(),"Unique":df[cats].nunique(),"Most common":df[cats].apply(lambda s:s.mode().iloc[0] if not s.mode().empty else ""),"Frequency":df[cats].apply(lambda s:int(s.value_counts().iloc[0]) if not s.value_counts().empty else 0)})
        st.dataframe(categorical_summary,use_container_width=True)
elif page=="Text analysis":
    text_cols=[c for c in df.columns if df[c].dtype=='object']
    if not text_cols: st.info("Upload a dataset with a text column to get started.")
    else:
        col=st.selectbox("Text column",text_cols); texts=df[col].dropna().astype(str); st.caption(f"Analyzing {len(texts):,} non-empty entries")
        t1,t2,t3=st.tabs(["Sentiment","Common phrases","Text preview"])
        with t1:
            try:
                from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
                analyzer=SentimentIntensityAnalyzer()
                scores=texts.map(lambda v: analyzer.polarity_scores(v)['compound'])
                label=scores.map(lambda x:"Positive" if x>=.05 else "Negative" if x<=-.05 else "Neutral")
                cc=st.columns(3); cc[0].metric("Positive",f"{(label=='Positive').mean():.0%}"); cc[1].metric("Neutral",f"{(label=='Neutral').mean():.0%}"); cc[2].metric("Negative",f"{(label=='Negative').mean():.0%}")
                st.plotly_chart(px.histogram(pd.DataFrame({"VADER compound score":scores}),x="VADER compound score",nbins=24,color_discrete_sequence=["#237c58"]),use_container_width=True)
                st.dataframe(pd.DataFrame({"Text":texts,"VADER score":scores,"Sentiment":label}).head(25),use_container_width=True,hide_index=True)
            except ImportError: st.warning("Install vaderSentiment to enable VADER scoring.")
        with t2:
            ngram=st.select_slider("Phrase length",options=[1,2,3],value=2,format_func=lambda n:{1:"Words",2:"2-word phrases",3:"3-word phrases"}[n])
            try:
                vec=CountVectorizer(stop_words="english",ngram_range=(ngram,ngram),max_features=20)
                mat=vec.fit_transform(texts); freq=np.asarray(mat.sum(axis=0)).ravel(); words=vec.get_feature_names_out(); pairs=sorted(zip(words,freq),key=lambda z:-z[1])[:15]
                if pairs: st.plotly_chart(px.bar(pd.DataFrame(pairs,columns=["Phrase","Count"]).sort_values("Count"),x="Count",y="Phrase",orientation="h",color_discrete_sequence=["#237c58"]),use_container_width=True)
                else: st.info("No phrases found.")
            except ValueError: st.info("Not enough text to extract phrases.")
        with t3: st.dataframe(texts.rename("Text").to_frame(),use_container_width=True)
elif page=="Clustering":
    if len(num)<2: st.info("K-means needs at least two numeric variables.")
    else:
        features=st.multiselect("Variables for clustering",num,default=num[:min(3,len(num))]); k=st.slider("Number of clusters (k)",2,10,3)
        if len(features)<2: st.info("Choose at least two variables.")
        else:
            arr=SimpleImputer(strategy="median").fit_transform(df[features]); scale=StandardScaler(); X=scale.fit_transform(arr)
            if len(df)>=k:
                model=KMeans(n_clusters=k,random_state=42,n_init=10); labels=model.fit_predict(X)
                xidx,yidx=0,1
                result=df.copy(); result["Cluster"]=labels.astype(str)
                score=silhouette_score(X,labels,sample_size=min(2000,len(X)),random_state=42) if len(set(labels))>1 else None
                c1,c2=st.columns(2); c1.metric("Silhouette score",f"{score:.3f}" if score is not None else "—"); c2.metric("Features",len(features))
                st.plotly_chart(px.scatter(result,x=features[xidx],y=features[yidx],color="Cluster",template="plotly_white",color_discrete_sequence=["#237c58","#a0c83c","#5473a8","#e18c54","#9a6d9e"]),use_container_width=True)
                st.download_button("Download clustered data",result.to_csv(index=False),"clustered_data.csv","text/csv")
            else: st.warning("Choose fewer clusters than rows.")
elif page=="Regression":
    regression_tab,credit_tab=st.tabs(["Standard regression","Credit default notebook workflow"])
    with regression_tab:
        mode=st.radio("Model type",["Linear regression (OLS)","OLS variable selection","Logistic regression"],horizontal=True)
        binary_targets=[c for c in df.columns if df[c].nunique(dropna=True)==2]
        is_linear=mode.startswith("Linear") or mode=="OLS variable selection"
        target_options=num if is_linear else binary_targets
        if (is_linear and len(num)<2) or (mode.startswith("Logistic") and not binary_targets): st.info("Choose a numeric outcome for linear regression or a two-class outcome for logistic regression.")
        else:
            target=st.selectbox("Outcome variable",target_options)
            predictor_options=[c for c in df.columns if c!=target and c not in [x for x in df.columns if df[x].dtype=='object' and df[x].nunique()>30]]
            default_predictors=predictor_options if mode=="OLS variable selection" else [c for c in num if c!=target][:min(2,len(num)-1)]
            predictors=st.multiselect("Candidate predictors" if mode=="OLS variable selection" else "Predictors",predictor_options,default=default_predictors)
            if predictors:
                clean=df[[target]+predictors].dropna()
                if mode=="OLS variable selection":
                    selector_controls=st.columns(2)
                    method=selector_controls[0].selectbox("Selection process",["Forward","Backward","Stepwise"],help="Stepwise selection can add and remove terms at each iteration.")
                    criterion=selector_controls[1].selectbox("Selection criterion",["AIC","BIC"],help="The procedure adds or removes a whole predictor term when it improves the selected information criterion.")
                    candidate_design=pd.get_dummies(clean[predictors],drop_first=True,dtype=float)
                    candidate_design=sm.add_constant(candidate_design,has_constant="add")
                    st.caption(f"Selection uses {len(clean):,} complete cases for every candidate model so the AIC/BIC scores are comparable.")
                    if len(clean)<=candidate_design.shape[1]:
                        st.warning("There are too few complete rows for this candidate set. Choose fewer predictors or provide more data.")
                    else:
                        selected_terms,fit,selection_trace=select_ols_terms(clean,target,predictors,method,criterion)
                        m=st.columns(4); m[0].metric("Selected terms",len(selected_terms)); m[1].metric("R²",f"{fit.rsquared:.3f}"); m[2].metric("Adjusted R²",f"{fit.rsquared_adj:.3f}"); m[3].metric(criterion,f"{getattr(fit,criterion.lower()):.1f}")
                        st.markdown("#### Selected predictors")
                        st.write(", ".join(selected_terms) if selected_terms else "No predictor improved the intercept-only model under this criterion.")
                        st.markdown("#### Selection path")
                        st.dataframe(selection_trace.style.format({"AIC":"{:.2f}","BIC":"{:.2f}"}),use_container_width=True,hide_index=True)
                        st.markdown("#### Final OLS summary")
                        st.code(fit.summary().as_text(),language="text")
                elif mode.startswith("Linear"):
                    X=sm.add_constant(pd.get_dummies(clean[predictors],drop_first=True,dtype=float)); y=clean[target]
                    fit=sm.OLS(y,X).fit(); r2=fit.rsquared; adj=fit.rsquared_adj
                    m=st.columns(4); m[0].metric("R²",f"{r2:.3f}"); m[1].metric("Adjusted R²",f"{adj:.3f}"); m[2].metric("AIC",f"{fit.aic:.1f}"); m[3].metric("BIC",f"{fit.bic:.1f}")
                    st.markdown("#### Coefficients"); st.dataframe(pd.DataFrame({"Coefficient":fit.params,"Std. error":fit.bse,"t":fit.tvalues,"p-value":fit.pvalues}),use_container_width=True)
                    c1,c2=st.columns(2); c1.metric("RMSE",f"{np.sqrt(fit.mse_resid):.3f}"); c2.metric("Observations",f"{int(fit.nobs):,}")
                    actual=pd.DataFrame({"Actual":y,"Fitted":fit.fittedvalues,"Residual":fit.resid})
                    d1,d2=st.columns(2)
                    d1.plotly_chart(px.scatter(actual,x="Actual",y="Fitted",template="plotly_white",color_discrete_sequence=["#237c58"],title="Actual vs fitted values").add_shape(type="line",x0=float(actual["Actual"].min()),x1=float(actual["Actual"].max()),y0=float(actual["Actual"].min()),y1=float(actual["Actual"].max()),line={"dash":"dash","color":"#98a59d"}),use_container_width=True)
                    d2.plotly_chart(px.scatter(actual,x="Fitted",y="Residual",template="plotly_white",color_discrete_sequence=["#5473a8"],title="Residuals vs fitted values").add_hline(y=0,line_dash="dash",line_color="#98a59d"),use_container_width=True)
                    st.markdown("#### OLS model statistics"); st.dataframe(pd.DataFrame({"Metric":["R²","Adjusted R²","AIC","BIC","RMSE","F statistic","F-test p-value","Observations"],"Value":[r2,adj,fit.aic,fit.bic,np.sqrt(fit.mse_resid),fit.fvalue,fit.f_pvalue,int(fit.nobs)]}).set_index("Metric").style.format("{:.4f}"),use_container_width=True)
                    st.expander("Full OLS summary").code(fit.summary().as_text())
                else:
                    if clean[target].nunique()!=2: st.warning("Choose a binary outcome with exactly two classes.")
                    else:
                        X=pd.get_dummies(clean[predictors],drop_first=True,dtype=float); y=clean[target]
                        strat=y if y.value_counts().min()>=2 else None
                        if len(y)>5:
                            Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,random_state=42,stratify=strat)
                            scaler=StandardScaler(); Xtr=scaler.fit_transform(Xtr); Xte=scaler.transform(Xte)
                            model=LogisticRegression(max_iter=1000).fit(Xtr,ytr); pred=model.predict(Xte)
                            m=st.columns(3); m[0].metric("Accuracy",f"{accuracy_score(yte,pred):.3f}"); m[1].metric("Test rows",len(yte)); m[2].metric("Classes",y.nunique())
                            st.markdown("#### Confusion matrix"); st.dataframe(pd.DataFrame(confusion_matrix(yte,pred,labels=model.classes_),index=[f"Actual {x}" for x in model.classes_],columns=[f"Predicted {x}" for x in model.classes_]))
                            st.markdown("#### Coefficients"); st.dataframe(pd.DataFrame({"Feature":X.columns,"Coefficient":model.coef_[0],"Odds ratio":np.exp(model.coef_[0])}).sort_values("Coefficient",key=abs,ascending=False),use_container_width=True,hide_index=True)
                        else: st.warning("Provide more rows to fit logistic regression.")
            else: st.info("Select at least one predictor.")
        st.caption("OLS variable selection supports forward, backward, and bidirectional stepwise procedures using AIC or BIC. Logistic models use scikit-learn with a 75/25 holdout split.")
    
    with credit_tab:
        render_credit_default_workflow(df)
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
