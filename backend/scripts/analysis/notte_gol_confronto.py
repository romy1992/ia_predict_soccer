"""Goal/No Goal e Under/Over 1,5/2,5/3,5 dal modello sui gol attesi, contro il modello in produzione (agente notte-gol, 2026-12-08).

Per ogni mercato riaddestra su ogni fold temporale (finestre di test del dataset di produzione, `market_splits`)
il candidato `goal_dist_v1` e il modello in uso del registry (o, se non c'e', il file indicato), e confronta sulle
STESSE righe: log loss, Brier, ECE, AUC, intervallo bootstrap 95% del delta di log loss, fold migliori, mercato
senza margine (dove ci sono le quote), blend col mercato e `classification` (matrice di confusione, accuracy, report).

Uso (da backend/, DATABASE_URL puntato alla copia locale; il registry e' un bucket finto su disco):
    GOL_BUCKET=/percorso/bucket_gol GOL_OUT=/percorso/risultati python scripts/analysis/notte_gol_confronto.py goal_no_goal under_over_2_5
Per U/O 1,5 e 3,5 senza production nel registry: `GOL_PROD_PKL_DIR=<cartella con prod_<mercato>.pkl>`.
"""
import datetime as dt, pathlib, os, sys
BACKEND=os.path.abspath(os.path.join(os.path.dirname(__file__),"..",".."))
sys.path.insert(0,BACKEND)
import sys, os, json, time, pickle
os.environ.setdefault("DATABASE_URL","postgresql://soccer:soccer@localhost:5432/match_db"); os.environ.setdefault("DATABASE_SCHEMA","public")
os.environ["LOKY_MAX_CPU_COUNT"]="2"
import numpy as np, pandas as pd, joblib

from tests.support.fake_bucket import DiskS3Client  # noqa: E402
from src.storage import bucket_store  # noqa: E402


def INSTALL_BUCKET():
    bucket_store.set_client_for_tests(DiskS3Client(os.environ.get("GOL_BUCKET", "./bucket_gol")), "gol")


INSTALL_BUCKET()
from sklearn.base import clone
from src.ml.evaluation.same_fold_gate import fold_probabilities, compare_on_same_folds, market_fair_probability, SameFoldGatePolicy
from src.ml.evaluation.probability_metrics import compute_probability_metrics
from src.ml.markets.profile_datasets import build_profile_dataset
from src.ml.markets.goal_model.training import default_estimator, market_splits
from src.ml.markets.goal_model.dataset import GOAL_DIST_TARGET_BY_MARKET, META_COLUMNS
from src.ml.serving.feature_profiles import FEATURE_SET_GOAL_DIST, FEATURE_SET_LEGACY, FEATURE_SET_GG_WIDE
from src.service_ia.training import train_multi_market as tm
from src.service_ia.training.market_service.filter_market_service import FilterMarketService
W=os.environ.get("GOL_PROD_PKL_DIR","."); W=W if W.endswith("/") else W+"/"; R=os.environ.get("GOL_OUT","."); R=R if R.endswith("/") else R+"/"; os.makedirs(R,exist_ok=True)
SEASONS=[2019,2020,2021,2022,2023,2024,2025,2026]
svc=FilterMarketService()
cache=R+"goal_dist.pkl"
if os.path.exists(cache): D=pd.read_pickle(cache)
else:
    D=build_profile_dataset(svc,"goal_no_goal",SEASONS,FEATURE_SET_GOAL_DIST); D.to_pickle(cache)
D=D.sort_values(["prediction_at","id_fixture"]).reset_index(drop=True)
fix=D["id_fixture"].to_numpy()
def m4(o,col="probability"):
    m=compute_probability_metrics(o["y_true"].to_numpy(),o[col].to_numpy(),n_bins=10); return {k:float(m[k]) for k in ("log_loss","brier","ece","auc")}
def ll(y,p): p=np.clip(p,1e-12,1-1e-12); return -(y*np.log(p)+(1-y)*np.log(1-p))
out={}
for market in sys.argv[1:]:
    t0=time.time(); target=GOAL_DIST_TARGET_BY_MARKET[market]; y=D[f"y_{target}"].astype(int)
    X=D.drop(columns=[c for c in D.columns if c.startswith("y_")]).drop(columns=[c for c in META_COLUMNS if c in D.columns])
    sp=tm._filter_valid_splits(y,market_splits(D,market))
    est=default_estimator(market)
    oc=fold_probabilities(est,X,y,sp).rename(columns={"probability":"p_cand"})
    # produzione
    if market in ("goal_no_goal","under_over_2_5"):
        from src.service_ia.training.model_registry import ModelRegistry
        prod=tm._production_for_comparison(market); pest,pcols,pfs=prod["estimator"],prod["columns"],prod["feature_set"]
    else:
        pest=joblib.load(W+f"prod_{market}.pkl"); pfs=FEATURE_SET_LEGACY
        ref=build_profile_dataset(svc,market,SEASONS,pfs); pcols=[c for c in ref.columns if c not in ("y","market","id_fixture","season","league","prediction_at")]
    ref=build_profile_dataset(svc,market,SEASONS,pfs)
    pX=tm._frame_by_fixture(ref,fix)
    op=fold_probabilities(pest,pX,y,sp,columns=pcols,require_complete=True,min_train_rows=200,min_test_rows=30).rename(columns={"probability":"p_prod"})
    f=oc.merge(op[["fold","index","p_prod"]],on=["fold","index"],how="inner")
    # mercato
    mk,why=market_fair_probability(D if market!="goal_no_goal" else D,market)
    f["p_mkt"]=mk.iloc[f["index"].to_numpy()].to_numpy() if mk is not None else np.nan
    res={"righe_comuni":int(len(f)),"folds":int(f["fold"].nunique()),"base_rate":float(y.iloc[f["index"]].mean())}
    res["candidato"]=m4(f,"p_cand"); res["produzione"]=m4(f,"p_prod")
    fy=f["y_true"].to_numpy(); d=ll(fy,f["p_cand"].to_numpy())-ll(fy,f["p_prod"].to_numpy())
    rng=np.random.default_rng(42); b=d[rng.integers(0,len(d),size=(1000,len(d)))].mean(axis=1)
    res["delta_ll_vs_produzione"]=float(d.mean()); res["delta_ll_ci95"]=[float(np.percentile(b,2.5)),float(np.percentile(b,97.5))]
    res["fold_ll_migliori"]=f"{sum(ll(g.y_true.to_numpy(),g.p_cand.to_numpy()).mean()<ll(g.y_true.to_numpy(),g.p_prod.to_numpy()).mean() for _,g in f.groupby('fold'))}/{f['fold'].nunique()}"
    res["costante_train"]={"log_loss":float(np.mean([ll(g.y_true.to_numpy(),np.full(len(g),y.iloc[sp[int(k)][0]].mean())).mean() for k,g in f.groupby('fold')]))}
    mm=f.dropna(subset=["p_mkt"])
    if len(mm)>0:
        res["mercato"]={"righe":int(len(mm)),"copertura":float(len(mm)/len(f)),"mercato":m4(mm,"p_mkt"),"candidato":m4(mm,"p_cand"),"produzione":m4(mm,"p_prod")}
        dm=ll(mm.y_true.to_numpy(),mm.p_cand.to_numpy())-ll(mm.y_true.to_numpy(),mm.p_mkt.to_numpy())
        bm=dm[rng.integers(0,len(dm),size=(1000,len(dm)))].mean(axis=1); res["mercato"]["delta_ll_cand_vs_mercato"]=float(dm.mean()); res["mercato"]["ci95"]=[float(np.percentile(bm,2.5)),float(np.percentile(bm,97.5))]
        # blend con il mercato
        res["mercato"]["blend"]={str(w):m4(mm.assign(p=w*mm.p_cand+(1-w)*mm.p_mkt),"p") for w in (0.0,0.25,0.5,0.75)}
    # classification (gate) del candidato su tutte le righe del suo test
    from src.ml.evaluation.classification_report import compute_compact_classification_summary
    res["classification_candidato"]=compute_compact_classification_summary(oc["y_true"],oc["p_cand"])
    res["righe_test_candidato"]=int(len(oc)); res["candidato_su_tutte_le_righe_di_test"]=m4(oc,"p_cand")
    # coerenza linee
    out[market]=res; res["secs"]=round(time.time()-t0)
    print(market,json.dumps({k:res[k] for k in ("righe_comuni","candidato","produzione","delta_ll_vs_produzione","delta_ll_ci95","fold_ll_migliori")},default=str),flush=True)
    json.dump(res,open(R+f"report_{market}.json","w"),indent=1,default=str)
