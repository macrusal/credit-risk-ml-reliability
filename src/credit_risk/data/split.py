"""Separação treino/avaliação/produção estratificada pelo alvo, sem dividir linhas repetidas."""

from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from credit_risk.data.loader import FEATURE_COLUMNS, TARGET

DEFAULT_SEED = 42
TRAIN_SIZE = 0.6
# O restante (40%) é dividido igualmente entre avaliação e produção.
EVALUATION_SHARE_OF_REST = 0.5


@dataclass(frozen=True)
class DataSplit:
    train: pd.DataFrame
    evaluation: pd.DataFrame
    production: pd.DataFrame

    def partitions(self) -> dict[str, pd.DataFrame]:
        return {"train": self.train, "evaluation": self.evaluation, "production": self.production}


def feature_group_ids(df: pd.DataFrame) -> pd.Series:
    """Mesmo id de grupo para linhas com features idênticas (ignora ID e alvo)."""
    return df.groupby(FEATURE_COLUMNS, sort=False, dropna=False).ngroup()


def split_dataset(df: pd.DataFrame, seed: int = DEFAULT_SEED) -> DataSplit:
    """Sorteia grupos inteiros, estratificando pelo alvo da 1ª linha de cada grupo."""
    groups = feature_group_ids(df)
    group_labels = df[TARGET].groupby(groups).first()
    train_groups, rest_groups = train_test_split(
        group_labels.index,
        train_size=TRAIN_SIZE,
        stratify=group_labels,
        random_state=seed,
    )
    evaluation_groups, production_groups = train_test_split(
        rest_groups,
        train_size=EVALUATION_SHARE_OF_REST,
        stratify=group_labels.loc[rest_groups],
        random_state=seed,
    )
    return DataSplit(
        train=df[groups.isin(train_groups)],
        evaluation=df[groups.isin(evaluation_groups)],
        production=df[groups.isin(production_groups)],
    )


def summarize_split(split: DataSplit) -> dict[str, dict[str, Any]]:
    """Contagens e taxa de inadimplência por partição (somente agregados)."""
    total = sum(len(part) for part in split.partitions().values())
    return {
        name: {
            "rows": len(part),
            "share": round(len(part) / total, 4),
            "defaults": int(part[TARGET].sum()),
            "default_rate": round(float(part[TARGET].mean()), 4),
        }
        for name, part in split.partitions().items()
    }
