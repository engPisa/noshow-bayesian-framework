"""Replica o protocolo H1/H3 da clínica (7 configurações) na base externa OpenML 43439 (Vitória/ES).

Uso: PYTHONHASHSEED=0 .venv/bin/python scripts/run_openml_configs.py [temporal] [cv] [--repeticoes 3]

Mesmo protocolo do scripts/run_h3.py:
- C0 (variáveis originais), C0+S (originais + RobustScaler + SMOTENC), C1 (engenharia sem SMOTENC)
  e quatro C3 (engenharia + SMOTENC sem escalonador, MinMax, Standard, Robust);
- seleção interna por AP: faixas {3, 5}, ESS {1, 10, 100} e razão do SMOTENC {0,25; 0,5; 1};
- correção da priori após SMOTENC; Hill-Climb com até 3 pais; redução ao Manto de Markov;
- validação cruzada 5 dobras × N repetições, agrupando registros idênticos (sem PatientId nesta cópia);
- corte temporal: consultas até 31/05/2016 no treino e junho/2016 no teste (BIC e AIC).

Diferenças inevitáveis em relação à clínica: não há identificador de paciente (sem histórico nem
agrupamento por pessoa) e não há clima. O C0 usa só as colunas originais; as datas cruas ficam de fora,
como na clínica. Por isso a antecedência de marcação só existe nas configurações com engenharia.
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from noshow.evaluation import repeated_group_folds
from noshow.experiments import run_config

RAIZ = Path(__file__).resolve().parents[1]
DADOS = RAIZ / "data" / "external" / "vitoria_es_openml43439.csv"
SAIDA = RAIZ / "resultados" / "openml_configuracoes"

CONFIGS = {
    "C0": ("C0 bruto", "raw", "sem", False),
    "C0_smote": ("C0 bruto + SMOTENC (robust)", "raw", "robust", True),
    "C1": ("C1 engenharia", "eng", "sem", False),
    "C3_sem": ("C3 engenharia + SMOTENC (sem escalonador)", "eng", "sem", True),
    "C3_minmax": ("C3 engenharia + SMOTENC (minmax)", "eng", "minmax", True),
    "C3_standard": ("C3 engenharia + SMOTENC (standard)", "eng", "standard", True),
    "C3_robust": ("C3 engenharia + SMOTENC (robust)", "eng", "robust", True),
}
FLAGS = ["Scholarship", "Hipertension", "Diabetes", "Alcoholism", "Handcap", "SMS_received"]


def load_inputs():
    v = pd.read_csv(DADOS)
    v = v[v["Age"] >= 0].reset_index(drop=True)
    sched_ts = pd.to_datetime(v["ScheduledDay"]).dt.tz_localize(None)
    appt = pd.to_datetime(v["AppointmentDay"]).dt.tz_localize(None).dt.normalize()
    lead = (appt - sched_ts.dt.normalize()).dt.days
    keep = (lead >= 0).to_numpy()
    v, sched_ts, appt, lead = v[keep].reset_index(drop=True), sched_ts[keep].reset_index(drop=True), \
        appt[keep].reset_index(drop=True), lead[keep].reset_index(drop=True)
    y = (v["No-show"].astype(str).str.lower() == "yes").astype(int).to_numpy()

    # Grupos: registros idênticos em todos os campos originais (exceto ID do agendamento e desfecho).
    campos = [c for c in v.columns if c not in {"AppointmentID", "No-show"}]
    groups = v.groupby(campos, sort=False, dropna=False).ngroup().to_numpy()

    # C0: colunas originais como chegam (datas cruas excluídas, como na clínica).
    raw_cat = ["Gender", "Neighbourhood"] + FLAGS
    raw_cont = ["Age"]
    X_raw = v[raw_cat + raw_cont].copy()
    for c in raw_cat:
        X_raw[c] = X_raw[c].astype(str)

    # Engenharia: antecedência, calendário, faixa etária e bairro agrupado no treino (min. 300).
    eng = pd.DataFrame({
        "Gender": v["Gender"].astype(str),
        "faixa_etaria": pd.cut(v["Age"], [-1, 5, 17, 39, 59, 200],
                               labels=["0-5", "6-17", "18-39", "40-59", "60+"]).astype(str),
        "dia_semana": appt.dt.day_name().astype(str),
        "mesmo_dia": (lead == 0).astype(int).astype(str),
        "city": v["Neighbourhood"].astype(str),       # auxiliar: FoldCategories agrupa em city_grp
        "Age": v["Age"].astype(float),
        "dias_antecedencia": lead.astype(float),
        "hora_marcacao": sched_ts.dt.hour.astype(float),
    })
    for c in FLAGS:
        eng[c] = v[c].astype(str)
    eng["city_grp"] = eng["city"]
    eng_cat = ["Gender", "faixa_etaria", "dia_semana", "mesmo_dia", "city_grp"] + FLAGS
    eng_cont = ["Age", "dias_antecedencia", "hora_marcacao"]
    return y, groups, appt, {"raw": (X_raw, raw_cat, raw_cont), "eng": (eng, eng_cat, eng_cont)}


def inner_split(y, groups, dates, temporal, seed):
    if temporal:
        cut = dates.sort_values().iloc[int(0.75 * len(dates))]
        return np.where(dates < cut)[0], np.where(dates >= cut)[0]
    _, _, tr, va = next(repeated_group_folds(y, groups, n_splits=5, n_repeats=1, seed=seed))
    return tr, va


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("etapas", nargs="*", help="temporal e/ou cv; padrão: ambas")
    parser.add_argument("--repeticoes", type=int, default=3)
    parser.add_argument("--max-folds", type=int)
    parser.add_argument("--configs", nargs="+", choices=CONFIGS, default=list(CONFIGS))
    parser.add_argument("--saida", type=Path, default=SAIDA)
    args = parser.parse_args()
    etapas = args.etapas or ["temporal", "cv"]
    if os.environ.get("PYTHONHASHSEED") != "0":
        parser.error("Defina PYTHONHASHSEED=0 para resultados reprodutíveis.")
    args.saida.mkdir(parents=True, exist_ok=True)

    y, groups, appt, bases = load_inputs()
    print(f"{len(y):,} linhas | prevalência {y.mean():.2%} | grupos {len(np.unique(groups)):,}", flush=True)

    def evaluate(tr, te, temporal, scoring, seed):
        split = inner_split(y[tr], groups[tr], appt.iloc[tr].reset_index(drop=True), temporal, seed)
        for code in args.configs:
            name, base, scaler, smote = CONFIGS[code]
            X, cat, cont = bases[base]
            t = time.time()
            row = run_config(name, X.iloc[tr], y[tr], X.iloc[te], y[te], cat, cont, scaler, smote,
                             scoring=scoring, seed=seed, inner_split=split,
                             repair_derived=False, correct_prior=True, coherent_history=False,
                             ess_grid=(1.0, 10.0, 100.0), n_bins_grid=(3, 5),
                             sampling_grid=(0.25, 0.5, 1.0))
            row.pop("selecao_interna", None)
            print(f"  {name}: AP={row['pr_auc']:.4f} AUC={row['roc_auc']:.4f} ESS={row['ess']:g} "
                  f"faixas={row['n_bins']} manto=[{row['manto']}] ({time.time() - t:.0f}s)", flush=True)
            yield row

    for stage in etapas:
        rows, t0 = [], time.time()
        if stage == "cv":
            out = args.saida / "validacao_cruzada.csv"
            folds = repeated_group_folds(y, groups, n_splits=5, n_repeats=args.repeticoes)
            for i, (r, f, tr, te) in enumerate(folds):
                if args.max_folds is not None and i >= args.max_folds:
                    break
                print(f"CV repetição {r}, dobra {f}", flush=True)
                rows.extend({"rep": r, "fold": f, **row} for row in evaluate(tr, te, False, "bic-d", 42 + r))
                pd.DataFrame(rows).to_csv(out, index=False)
        else:
            out = args.saida / "validacao_temporal.csv"
            tr = np.where(appt <= "2016-05-31")[0]
            te = np.where(appt >= "2016-06-01")[0]
            print(f"Temporal: treino {len(tr):,} (até 31/05) | teste {len(te):,} (junho) | "
                  f"prevalência teste {y[te].mean():.2%}", flush=True)
            for scoring in ["bic-d", "aic-d"]:
                rows.extend({"criterio": scoring[:3].upper(), **row}
                            for row in evaluate(tr, te, True, scoring, 42))
                pd.DataFrame(rows).to_csv(out, index=False)
        print(f"{stage}: {len(rows)} linhas em {time.time() - t0:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
