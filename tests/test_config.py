from axiom.config import AxiomConfig


def test_toy_config_loads() -> None:
    cfg = AxiomConfig.from_yaml("configs/toy.yaml")
    assert cfg.model.n_layers == 4
    assert cfg.model.head_dim == 64
    assert cfg.model.n_rep == 2
    d = cfg.to_dict()
    again = AxiomConfig.from_dict(d)
    assert again.model.dim == cfg.model.dim
