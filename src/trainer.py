"""Model factory for graph CF and ReCAFR graph recommenders."""

from __future__ import annotations

from typing import Any, Dict

from src.data.steam_dataset import SteamDataset
from src.models.base import BaseRecommender
from src.models.cf.lightgcn import LightGCN
from src.models.cf.simgcl import SimGCL
from src.models.recafr import ReCAFR

GRAPH_MODELS = (
    "lightgcn",
    "simgcl",
    "recafr_lightgcn",
    "recafr_simgcl",
)


def build_graph_model(
    model_name: str,
    dataset: SteamDataset,
    model_cfg: Dict[str, Any],
) -> BaseRecommender:
    """Instantiate a graph CF or ReCAFR-wrapped graph recommender."""
    name = model_name.lower()
    emb_dim = int(model_cfg.get("emb_dim", 64))
    l2_reg = float(model_cfg.get("l2_reg", 1e-4))

    if name == "lightgcn":
        return LightGCN(
            dataset.num_users,
            dataset.num_items,
            emb_dim=emb_dim,
            n_layers=int(model_cfg.get("n_layers", 3)),
            l2_reg=l2_reg,
        )
    if name == "simgcl":
        return SimGCL(
            dataset.num_users,
            dataset.num_items,
            emb_dim=emb_dim,
            n_layers=int(model_cfg.get("n_layers", 2)),
            l2_reg=l2_reg,
            eps=float(model_cfg.get("eps", 0.1)),
            cl_weight=float(model_cfg.get("cl_weight", 0.05)),
            cl_temp=float(model_cfg.get("cl_temp", 0.2)),
        )
    if name.startswith("recafr_"):
        backbone_name = name.split("recafr_", 1)[1]
        backbone = build_graph_model(backbone_name, dataset, model_cfg)
        return ReCAFR(
            backbone=backbone,
            dataset=dataset,
            lambda_rev=float(model_cfg.get("lambda_rev", 0.05)),
            lambda_align=float(model_cfg.get("lambda_align", 0.05)),
            cl_temp=float(model_cfg.get("cl_temp", 0.2)),
            l2_reg=l2_reg,
            use_text_init=bool(model_cfg.get("use_text_init", True)),
            use_user_cl=bool(model_cfg.get("use_user_cl", True)),
            use_item_cl=bool(model_cfg.get("use_item_cl", True)),
            view_mode=str(model_cfg.get("view_mode", "mlp")),
            init_scale=float(model_cfg.get("init_scale", 0.1)),
            view_seed=int(model_cfg.get("view_seed", dataset.seed)),
        )
    raise ValueError(f"Unknown graph model '{model_name}'. Choose from: {GRAPH_MODELS}")
