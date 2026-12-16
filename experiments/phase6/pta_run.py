"""OOF PTA-IRT with upstream Fisher / LUPI code; withhold every test summary."""
import json
import os
import sys
import time
from pathlib import Path
from pta_inputs import ROOT, REPO, DATA, OUT, BUDGETS, SEED

sys.path.insert(0,str(REPO))
import pandas as pd
import numpy as np
import torch
import pta.estimate as estimate
import pta.selection as selection
from pta.models.Privileged_Deep_4PL_IRT import train_privileged_deep_4pl

CPU = torch.device('cpu')
EPOCHS = 50
MODEL_SEED = 42


def run_fold(fold):
    torch.set_num_threads(1)
    start = time.perf_counter()
    with np.load(DATA/'aligned.npz',allow_pickle=False) as src:
        train=np.flatnonzero(src['folds']!=fold).tolist()
        test=np.flatnonzero(src['folds']==fold).tolist()
        y=src['y']
        orig=src['original_rows']
        col=src['item_permutation']
    assert set(train).isdisjoint(test) and len(train)+len(test)==len(y)
    n_students,n_items=y.shape
    emb=torch.load(DATA/'summary_embeddings.pt',map_location='cpu',weights_only=True)
    # The training and calibration operators only receive history, with blank slots
    # for held-out agents to preserve the released network's one-hot dimensions.
    s=torch.zeros((n_students,n_items,emb.shape[-1]),dtype=torch.float32)
    s[train]=emb[orig[train]][:,col].float()
    del emb
    mask=np.zeros_like(y)
    weight=np.zeros_like(y)
    for a,f in [(mask,'summary_mask.npy'),(weight,'quality_weight.npy')]:
        a[train]=np.load(DATA/f,allow_pickle=False)[orig[train]][:,col]
    history=np.full_like(y,np.nan)
    history[train]=y[train]
    frame=pd.DataFrame(history)
    assert torch.count_nonzero(s[test])==0 and not mask[test].any()
    assert np.isnan(history[test]).all() and np.isfinite(history[train]).all()
    args=(frame,s,mask,weight,train,CPU,EPOCHS,MODEL_SEED)
    hp=json.loads((REPO/'results/_hp_ref_lupi.json').read_text())
    estimate.configure_hyperparams(**hp)
    shared=dict(delta_scale=selection.DSF_DELTA_SCALE,delta_l2=selection.DSF_DELTA_L2,a_delta_mode='add')
    selector=train_privileged_deep_4pl(
        *args,**shared,min_weight=selection.DSF_MIN_WEIGHT,
        lupi_lambda_teacher=.5,lupi_lambda_kl=.5)
    fisher=selection.privileged_4pl_summary_fisher_scores(
        selector,train,n_students,n_items,CPU,s,mask,weight,
        min_weight=selection.DSF_MIN_WEIGHT,reliability_mode=selection.DSF_RELIABILITY_MODE)
    rates=selection.train_item_pass_rates(history,train,n_items)
    assert np.isfinite(fisher).all() and np.isfinite(rates).all()
    anchors={k:selection.select_items_difficulty_stratified(
        fisher,rates,k,n_bins=7,binning="width",quota="prop") for k in BUDGETS}
    select_s=time.perf_counter()-start
    predictor=estimate.train_privileged_deep_lupi(
        *args,**shared,min_weight=hp['min_train_weight'])
    state=estimate.model_base_snapshot(predictor)
    training_s=time.perf_counter()-start-select_s
    result=dict(fold=fold,train=train,test=test,n_train_labels=len(train)*n_items,
                n_train_summaries=int(mask.sum()),test_summary_count=0,fold_seed=SEED,
                fit_seed=MODEL_SEED,selection_s=select_s,estimation_fit_s=training_s,predictions=[])
    for k,items in anchors.items():
        assert len(items)==len(set(items))==k
        for agent in test:
            # No other held-out answers or summaries are visible at calibration.
            obs=pd.DataFrame(np.full_like(y,np.nan))
            obs.iloc[agent,items]=y[agent,items]
            assert np.isfinite(obs.to_numpy()).sum()==k
            estimate.restore_model_base(predictor,state)
            estimate.calibrate_test_agent_theta(
                predictor,obs,s,agent,items,CPU,n_items,steps=80,
                lr=estimate.CALIB_LR,summary_mask=mask)
            probs=estimate.predict_item_probs_for_agent(predictor,agent,list(range(n_items)),n_items,CPU)
            assert np.isfinite(probs).all() and np.all((0<=probs)&(probs<=1))
            result['predictions'].append(dict(agent=agent,k=k,selected=items,
                pred_subset=probs[items].mean().item(),pred_full=probs.mean().item()))
    result['total_s']=time.perf_counter()-start
    path=OUT/f'fold-{fold}.json'
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False))
    tmp.replace(path)
    print('OOF complete',fold,round(result['total_s'],1),'s',flush=True)


if __name__=='__main__':
    run_fold(int(sys.argv[1]))
