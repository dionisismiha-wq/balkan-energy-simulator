from pathlib import Path
import time
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import duckdb
import statsmodels.formula.api as smf

st.set_page_config(page_title='BEIP 2.0 | Balkan Energy Intelligence', page_icon='⚡', layout='wide')
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
@st.cache_data
def load(name):
    p=DATA/name
    return pd.read_parquet(p) if p.suffix=='.parquet' else pd.read_csv(p)

def chart(fig):
    fig.update_layout(template='plotly_dark', paper_bgcolor='#111c2e', plot_bgcolor='#111c2e', margin=dict(l=25,r=25,t=45,b=25), legend_title_text='')
    st.plotly_chart(fig,use_container_width=True)

def table(df,name):
    st.dataframe(df,use_container_width=True,hide_index=True)
    st.download_button('Εξαγωγή CSV',df.to_csv(index=False).encode('utf-8-sig'),name+'.csv',key=name)

def image(name):
    st.image(str(DATA/name),use_container_width=True)

try:
    panel=load('balkan_master_panel.parquet')
except Exception as e:
    st.error(f'Αδυναμία φόρτωσης Master Panel: {e}'); st.stop()
labels={'gdp_pc_unified':'Κατά κεφαλήν ΑΕΠ','energy_pc_unified':'Κατά κεφαλήν ενέργεια','energy_per_gdp':'Ενεργειακή ένταση','coal_share_co2_pct':'Μερίδιο άνθρακα στις εκπομπές CO₂ (%)','unable_to_keep_warm_pct':'Αδυναμία επαρκούς θέρμανσης (%)','owner_pct_below_poverty_line':'Ιδιοκατοίκηση κάτω από όριο φτώχειας (%)','low_carbon_elec_pct':'Ηλεκτρισμός χαμηλού άνθρακα (%)','unemployment_pct':'Ανεργία (%)','ren_share_pct':'Μερίδιο ΑΠΕ (%)'}
percent=[c for c in panel if c.endswith('_pct') and c!='inflation_cpi_pct']
clean=panel.copy()
for c in percent:
    clean[c]=clean[c].where(clean[c].between(0,100))
modules=['01 · Executive Dashboard','02 · Country Explorer','03 · Comparative Analytics','04 · Energy Poverty','05 · Econometrics & Policy','06 · Machine Learning & XAI','07 · SEEPEX Forecasting','08 · Anomaly Detection','09 · SQL & Data Engineering','10 · Data Quality & Architecture']
st.sidebar.title('⚡ BEIP 2.0')
st.sidebar.caption('BALKAN ENERGY INTELLIGENCE PLATFORM')
page=st.sidebar.radio('Ενότητες',modules)
st.sidebar.divider()
st.sidebar.caption('Ερευνητική εφαρμογή • Πανεπιστήμιο Μακεδονίας')
st.title(page.split(' · ')[1])
st.caption('BEIP 2.0  /  Energy · Economy · Society · AI')
if page[:2] in ['01','02','03','04','05','06']:
    st.info('Ενοποιημένο panel 2000–2025: περιλαμβάνει υπολογιστικά συμπληρωμένες τιμές. Μη έγκυρα ποσοστά αποκλείονται από τις περιγραφικές απεικονίσεις. Οι συσχετίσεις δεν τεκμηριώνουν αιτιότητα.')

def metric_select(key):
    return st.selectbox('Δείκτης',list(labels),format_func=labels.get,key=key)

def year_select(key):
    years=sorted(panel.year.unique().tolist()); return st.selectbox('Έτος',years,index=years.index(2023) if 2023 in years else len(years)-1,key=key)

if page.startswith('01'):
    year=year_select('overview_year'); d=clean[clean.year==year]; m=metric_select('overview_metric')
    cols=st.columns(4)
    for col,(label,value) in zip(cols,[('Χώρες',d.iso3.nunique()),('Εγγραφές panel',len(panel)),('Μέσο κατά κεφαλήν ΑΕΠ',f'{d.gdp_pc_unified.mean():,.0f}'),('Μέση αδυναμία θέρμανσης',f'{d.unable_to_keep_warm_pct.mean():.1f}%')]): col.metric(label,value)
    # Kosovo is not consistently supported by ISO-based choropleths; keep it in the table.
    chart(px.choropleth(d,locations='iso3',color=m,hover_name='country',scope='europe',color_continuous_scale='Teal',labels=labels,title=f'{labels[m]} — {year}'))
    st.caption('Η χαρτογραφική βιβλιοθήκη ενδέχεται να μην απεικονίζει το XKX. Ο πίνακας περιλαμβάνει όλες τις χώρες. Οι μέσοι είναι μη σταθμισμένοι.')
    table(d[['country','region_group',m]].sort_values(m,ascending=False),'overview')
elif page.startswith('02'):
    country=st.selectbox('Χώρα',sorted(clean.country.unique())); d=clean[clean.country==country].sort_values('year'); m=metric_select('country_metric')
    chart(px.line(d,x='year',y=m,markers=True,labels=labels,title=country)); table(d[['year']+list(labels)],'country')
elif page.startswith('03'):
    m=metric_select('compare_metric'); countries=st.multiselect('Χώρες',sorted(clean.country.unique()),default=sorted(clean.country.unique()))
    d=clean[clean.country.isin(countries)]; chart(px.line(d,x='year',y=m,color='country',labels=labels)); g=d.groupby(['year','region_group'],as_index=False)[m].mean(); chart(px.line(g,x='year',y=m,color='region_group',labels=labels,title='Μη σταθμισμένοι μέσοι ομάδων')); table(g,'comparison')
elif page.startswith('04'):
    year=year_select('poverty_year'); d=clean[clean.year==year]; m='unable_to_keep_warm_pct'
    chart(px.bar(d.sort_values(m),x=m,y='country',color='region_group',orientation='h',labels=labels)); chart(px.scatter(d,x='gdp_pc_unified',y=m,color='region_group',hover_name='country',labels=labels)); table(d[['country',m,'owner_pct_below_poverty_line']],'poverty')
elif page.startswith('05'):
    st.subheader('Διερευνητική εκτίμηση Fixed Effects')
    st.caption('Νέα εκτίμηση από το διαθέσιμο panel, όχι αυτόματη αναπαραγωγή του πίνακα της διπλωματικής.')
    a,b=st.slider('Περίοδος εκτίμησης',2000,2025,(2005,2022)); d=clean[clean.year.between(a,b)].copy()
    terms=['log_energy_pc','energy_per_gdp','low_carbon_elec_pct','coal_share_co2_pct','inflation_cpi_pct']; d=d.dropna(subset=['log_gdp_pc']+terms)
    if len(d)>len(terms)+d.iso3.nunique()+d.year.nunique():
        fit=smf.ols('log_gdp_pc ~ '+' + '.join(terms)+' + C(iso3) + C(year)',data=d).fit(cov_type='HC3')
        st.write(f'N = {int(fit.nobs)} | R² = {fit.rsquared:.4f} | HC3')
        ci=fit.conf_int().loc[terms]; table(pd.DataFrame({'Variable':terms,'Coefficient':fit.params[terms].values,'p_value':fit.pvalues[terms].values,'CI_low':ci[0].values,'CI_high':ci[1].values}),'fixed_effects')
        st.subheader('Υποθετικό σενάριο ενέργειας'); change=st.slider('Μεταβολή κατά κεφαλήν ενέργειας (%)',-30,60,10); beta=fit.params['log_energy_pc']; st.metric('Συσχετιστική μεταβολή ΑΕΠ (%)',f'{100*((1+change/100)**beta-1):.2f}%'); st.warning('Ceteris paribus υπολογισμός από τον εκτιμημένο συντελεστή. Δεν είναι αιτιακή πρόβλεψη ή εκτίμηση CBAM.')
    else: st.warning('Ανεπαρκείς παρατηρήσεις.')
elif page.startswith('06'):
    st.subheader('Καταγεγραμμένα αποτελέσματα Κεφαλαίου 4')
    st.caption('Συνοπτικές μετρικές από την προηγούμενη ανάλυση, όχι νέα εκπαίδευση μοντέλων.')
    scores=pd.DataFrame({'Model':['Baseline','Random Forest','Log-Ridge','XGBoost'],'MAE':[7382.9646,5650.9020,5458.5414,5892.8293],'RMSE':[8649.8448,7223.1242,7416.0749,7562.6149],'R2':[-.1387,.2059,.1629,.1295]}); chart(px.bar(scores,x='Model',y='MAE')); table(scores,'loco')
    st.subheader('K-Means — καταγεγραμμένες ομάδες 2017–2022'); table(pd.DataFrame({'Cluster':[1,2,3],'Countries':['Greece, Slovenia','Bulgaria, Bosnia, Croatia, Montenegro, Romania, Serbia','Albania, North Macedonia, Kosovo']}),'clusters')
    st.subheader('SEEPEX — SHAP'); s=load('seepex_shap_importance.csv'); chart(px.bar(s.sort_values('Relative_Importance_pct'),x='Relative_Importance_pct',y='Feature',orientation='h')); image('seepex_shap_beeswarm.png'); st.caption('SHAP για one-step XGBoost με πραγματικές παρελθοντικές τιμές, όχι αναδρομική πρόβλεψη 120 ωρών.')
elif page.startswith('07'):
    p=load('seepex_test_predictions.parquet'); scores=load('seepex_reconstructed_metrics.csv'); val=load('seepex_validation_metrics.csv'); hourly=load('seepex_hourly.parquet')
    cols=st.columns(3); cols[0].metric('Ωριαίες παρατηρήσεις',f'{len(hourly):,}'); cols[1].metric('Προβλέψεις',f'{len(p):,}'); cols[2].metric('Παράθυρα',p.Window.nunique())
    st.caption('Ιστορική αξιολόγηση 2016–2022. Μονάδα τιμής όπως στο dataset, χωρίς ανεξάρτητη επιβεβαίωση νομίσματος. Δεν είναι ζωντανή πρόβλεψη.')
    chart(px.line(hourly.assign(day=pd.to_datetime(hourly.timestamp_utc).dt.floor('D')).groupby('day',as_index=False).price.mean(),x='day',y='price',title='Ημερήσια μέση τιμή'))
    window=st.selectbox('Παράθυρο 120 ωρών',sorted(p.Window.unique())); models=st.multiselect('Μοντέλα',sorted(p.Model.unique()),default=sorted(p.Model.unique())); d=p[p.Window==window]; fig=go.Figure(); actual=d.drop_duplicates('timestamp_utc').sort_values('timestamp_utc'); fig.add_scatter(x=actual.timestamp_utc,y=actual.Actual,name='Actual',line=dict(color='white',width=3));
    for model in models:
        q=d[d.Model==model].sort_values('timestamp_utc'); fig.add_scatter(x=q.timestamp_utc,y=q.Predicted,name=model)
    chart(fig); table(scores,'forecast_metrics'); chart(px.bar(pd.concat([val.assign(Split='Validation'),scores.assign(Split='Test')]),x='Model',y='MAE',color='Split',barmode='group')); chart(px.line(load('seepex_daily_mae.csv'),x='Forecast_Day',y='MAE',color='Model',markers=True)); table(d,'forecast_window')
elif page.startswith('08'):
    d=load('seepex_if_test_results.parquet'); train=load('seepex_if_train_results.parquet'); threshold=train.price.quantile(.99); cols=st.columns(3); cols[0].metric('Test observations',len(d)); cols[1].metric('Anomalies',int(d.Anomaly.sum())); cols[2].metric('Reference threshold',f'{threshold:.2f}'); st.caption('Isolation Forest: ανίχνευση βάσει τρέχουσας τιμής και χαρακτηριστικών. Το όριο 99ου εκατοστημορίου είναι proxy, όχι ανεξάρτητη αληθής ετικέτα.')
    chart(px.scatter(d,x='timestamp_utc',y='price',color=d.Anomaly.astype(str),hover_data=['Anomaly_Score'])); chart(px.bar(load('seepex_if_monthly.csv'),x='Month',y='Anomaly_Rate_pct')); image('seepex_confusion_matrix_final.png'); table(load('seepex_classification_metrics.csv'),'classification'); table(load('seepex_if_summary.csv'),'anomaly_summary')
elif page.startswith('09'):
    st.caption('DuckDB in-memory: μόνο ερωτήματα SELECT, χωρίς πρόσβαση σε εξωτερικά αρχεία ή εγκατάσταση extensions.')
    query=st.text_area('SQL',"SELECT region_group, COUNT(*) AS n, AVG(gdp_pc_unified) AS avg_gdp FROM panel WHERE year BETWEEN 2015 AND 2023 GROUP BY region_group",height=150)
    if st.button('Εκτέλεση SQL'):
        con=duckdb.connect(':memory:',config={'enable_external_access':'false','threads':'2','memory_limit':'256MB'}); con.register('panel',panel)
        try:
            statements=con.extract_statements(query)
            if len(statements)!=1 or statements[0].type!=duckdb.StatementType.SELECT: raise ValueError('Επιτρέπεται μόνο ένα SELECT.')
            t=time.perf_counter(); result=con.execute('SELECT * FROM ('+query.strip().rstrip(';')+') AS result LIMIT 10000').df(); st.caption(f'Χρόνος εκτέλεσης: {(time.perf_counter()-t)*1000:.2f} ms • έως 10.000 γραμμές'); table(result,'sql_result')
        except Exception as e: st.error(str(e))
        finally: con.close()
    st.caption('Ο SQL explorer χρησιμοποιεί το αρχικό panel, χωρίς τον καθαρισμό ποσοστών των περιγραφικών γραφημάτων.')
else:
    st.subheader('Έλεγχος ποιότητας'); cols=st.columns(3); cols[0].metric('Γραμμές',len(panel)); cols[1].metric('Στήλες',len(panel.columns)); cols[2].metric('Διπλότυπα',int(panel.duplicated(['iso3','year']).sum())); quality=pd.DataFrame({'Variable':panel.columns,'Missing':panel.isna().sum().values,'Completeness_pct':100*panel.notna().mean().values,'Invalid_percentage':[int((panel[c].notna() & ~panel[c].between(0,100)).sum()) if c in percent else 0 for c in panel]}); chart(px.bar(quality,x='Completeness_pct',y='Variable',orientation='h')); table(quality,'quality'); st.subheader('Αρχιτεκτονική'); st.code('Kaggle ETL / ML → Parquet + CSV → GitHub → Streamlit\n                                  ↳ DuckDB / pandas → Plotly',language='text'); st.warning('Η πληρότητα δεν ισοδυναμεί με πρωτογενή παρατήρηση. Δεν υπάρχουν flags προέλευσης ανά κελί στο panel. Δεν υπάρχει grid_loss_pct στο διαθέσιμο αρχείο.'); st.write('Η εφαρμογή δεν εκτελεί ζωντανή συλλογή δεδομένων ούτε επανεκπαίδευση SEEPEX.')
