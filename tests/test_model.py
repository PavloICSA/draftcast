"""Model invariants that do not need the dataset."""
import numpy as np
import pandas as pd
import torch

from draftcast.domain.rules import DraftState
from draftcast.features.encoder import T_MAX, DraftEncoder, MatchContext, Vocabs
from draftcast.features.knowledge import KnowledgeState
from draftcast.features.records import GameRecord, PlayerGame
from draftcast.domain.rules import ROLES, ActionType
from draftcast.model.network import DraftNet, NetConfig

CHAMPS = [f"Champ{i}" for i in range(30)]


def _roster(prefix):
    return {r: f"{prefix}{i}" for i, r in enumerate(ROLES)}


def _vocabs():
    v = Vocabs()
    v.extend(CHAMPS, [f"a{i}" for i in range(5)] + [f"b{i}" for i in range(5)], ["A", "B"])
    return v


def _knowledge():
    kn = KnowledgeState()
    rec = GameRecord("g1", "s1", 1, "Bo3", pd.Timestamp("2025-01-01", tz="UTC"), ("A", "B"), 0, 0, 0,
                     (_roster("a"), _roster("b")),
                     [(0, ActionType.BAN, "Champ20", None), (0, ActionType.PICK, "Champ1", "TOP")],
                     [PlayerGame("a0", 0, "TOP", "Champ1", True, 0.5)])
    kn.update(rec)
    return kn


def _batch(enc_list):
    x = {k: torch.as_tensor(np.stack([getattr(e, k) for e in enc_list]))
         for k in ("tok_type", "champ", "player", "team", "role", "side")}
    x["num"] = torch.as_tensor(np.stack([e.num for e in enc_list]))
    x["mask"] = x["tok_type"] > 0
    return x


def test_encoding_shapes_and_swap_antisymmetry():
    v, kn = _vocabs(), _knowledge()
    enc = DraftEncoder(v)
    draft = DraftState(0, 0)
    for c in CHAMPS[10:16]:
        draft = draft.apply(c)
    draft = draft.apply("Champ1", "TOP")
    ctx = MatchContext(("A", "B"), (_roster("a"), _roster("b")))
    e = enc.encode(kn, ctx, draft)
    assert e.tok_type.shape == (T_MAX,) and e.num.shape[0] == T_MAX
    # swapping team order must give exactly the complementary probability
    ctx_sw = MatchContext(("B", "A"), (_roster("b"), _roster("a")))
    draft_sw = DraftState(1, 1, actions=tuple(type(a)(1 - a.team, a.action, a.champion, a.role) for a in draft.actions))
    net = DraftNet(NetConfig(*v.sizes())).eval()
    with torch.no_grad():
        p = torch.sigmoid(net.value_logit(_batch([e, enc.encode(kn, ctx_sw, draft_sw)])))
    assert abs(float(p[0] + p[1]) - 1.0) < 1e-5


def test_grow_keeps_old_embeddings():
    v = _vocabs()
    net = DraftNet(NetConfig(*v.sizes()))
    before = net.champ_emb.weight.detach().clone()
    v.extend(["BrandNewChamp"], ["newplayer"], ["NewTeam"])
    net.grow(*v.sizes())
    assert net.champ_emb.num_embeddings == len(v.champions)
    assert torch.equal(net.champ_emb.weight[: before.shape[0]], before)
    assert net.cfg.n_players == len(v.players)


def test_vocab_is_append_only_and_unknown_maps_to_unk():
    v = _vocabs()
    idx = v.champions.get("Champ3")
    v.extend(["Aaa"], [], [])
    assert v.champions.get("Champ3") == idx
    assert v.champions.get("NeverSeen") == 1
    assert Vocabs.from_json(v.to_json()).champions.get("Aaa") == v.champions.get("Aaa")
