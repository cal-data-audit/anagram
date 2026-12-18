"""CPU-only checks with tiny in-memory models. No weights are downloaded."""

from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="Install an Ettin or Qwen extra to run model tests")
pytest.importorskip("numba")

from anagram.detector.checkpoints import REVISIONS, checkpoint_path, config_path
from anagram.detector.decode import _merge_short, _windows, path, sentence_vote
from anagram.detector.inference import detect, score_batch
from anagram.detector.qwen import QwenDetector, window_batch
from anagram.preprocessing import Preprocessor
from anagram.training.common import Recipe, resume, save_progress
from anagram.training.crops import crops_for
from anagram.training.ettin import plateau
from anagram.training.prepare import pack, unpack
from anagram.training.targets import IGNORE, encode, prepare_document, window_targets
from anagram.validation import digest

ROOT = Path(__file__).parents[1]
PROSE = (ROOT / "examples/input.txt").read_text().strip()


@pytest.mark.parametrize("name", REVISIONS)
def test_hub_download_includes_detector_and_backbone_configs(name, tmp_path, monkeypatch):
    from huggingface_hub.utils import filter_repo_objects

    def download(repo_id, *, revision, allow_patterns, **kwargs):
        assert repo_id == "cal-data-audit/anagram-detector"
        assert revision == REVISIONS[name]
        paths = ["config.json", "backbone/config.json", "head.safetensors", "crf.json"]
        assert list(filter_repo_objects(paths, allow_patterns=allow_patterns)) == paths
        return str(tmp_path)

    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    assert checkpoint_path(name) == tmp_path


def test_checkpoint_config_prefers_standard_name_and_supports_old_exports(tmp_path):
    old = tmp_path / "model.json"
    old.touch()
    assert config_path(checkpoint_path(tmp_path)) == old
    current = tmp_path / "config.json"
    current.touch()
    assert config_path(checkpoint_path(tmp_path)) == current


class CharacterTokenizer:
    all_special_ids = []

    def __call__(self, text, **kwargs):
        return {
            "input_ids": [ord(c) for c in text],
            "offset_mapping": [(i, i + 1) for i in range(len(text))],
        }


def test_window_alignment_and_coverage():
    assert _windows(0, 512, 256) == []
    assert _windows(512, 512, 256) == [(0, 512)]
    for n in (3, 513, 769, 1100, 1500):
        ranges = _windows(n, 512, 256)
        assert ranges[0][0] == 0 and ranges[-1][1] == n
        assert set().union(*(set(range(a, b)) for a, b in ranges)) == set(range(n))
        assert len(set(ranges)) == len(ranges)


def test_viterbi_against_all_paths():
    rng = np.random.default_rng(21)
    unary = rng.standard_normal(size=(6, 3))
    costs = -rng.random(5)

    def score(route):
        return sum(unary[i, k] for i, k in enumerate(route)) + sum(
            costs[i] for i in range(len(route) - 1) if route[i] != route[i + 1]
        )

    assert tuple(path(unary, costs)) == max(product(range(3), repeat=6), key=score)
    assert sentence_vote(np.array([0, 1, 1, 2]), np.array([0, 0, 0, 1])).tolist() == [1, 1, 1, 2]
    assert _merge_short(np.array([0, 0, 1, 0, 0]), 2).tolist() == [0, 0, 0, 0, 0]


def test_character_tallies_mask_special_and_crossing_tokens():
    class Tokens:
        all_special_ids = [42]

        def __call__(self, *a, **k):
            return dict(
                input_ids=[2, 3, 4, 42, 5], offset_mapping=[(0, 1), (1, 2), (2, 4), (4, 5), (5, 6)]
            )

    document = {"document_id": "a", "origin": "output"}
    p = encode(
        document,
        "A bcde",
        [dict(start=0, end=3, label="H"), dict(start=3, end=6, label="AG")],
        Tokens(),
    )
    assert p.labels.tolist() == [0, IGNORE, IGNORE, IGNORE, 2]
    assert p.tallies.sum(0).tolist() == [3, 0, 3]
    assert window_targets(p.labels, p.tallies) == (7, 1)
    for before, after in zip(p.window(0, 5), unpack(pack(p.window(0, 5))), strict=True):
        assert np.array_equal(before, after)


def test_mixed_window_cutoff_is_strict():
    tallies = np.array([[10, 10, 0]])
    assert window_targets(np.array([0] * 17 + [1] * 3), tallies) == (4, 0)
    assert window_targets(np.array([0] * 16 + [1] * 4), tallies) == (4, 1)
    assert window_targets(np.array([IGNORE]), np.zeros((1, 3))) == (IGNORE, IGNORE)


def test_repeat2_token_head_observes_only_the_second_copy():
    ids, mask, n = window_batch([np.array([5, 6]), np.array([7, 8, 9])], 2, 0, "cpu")
    assert ids.shape == (2, 32) and mask.sum(1).tolist() == [4, 6]
    assert ids[0, :4].tolist() == [5, 6, 5, 6] and ids[1, :6].tolist() == [7, 8, 9, 7, 8, 9]

    class Backbone(torch.nn.Module):
        config = SimpleNamespace(hidden_size=1)

        def forward(self, input_ids, **kw):
            pos = torch.arange(input_ids.shape[1], dtype=torch.float32)
            return SimpleNamespace(
                last_hidden_state=pos[None, :, None].expand(len(input_ids), -1, -1)
            )

    net = QwenDetector(Backbone())
    with torch.no_grad():
        net.heads["token"].weight.fill_(1)
    _, token, _ = net(ids, mask, n, 2)
    assert token[0, :2, 0].tolist() == [2, 3] and token[1, :3, 0].tolist() == [3, 4, 5]
    assert net(ids, mask, n, 1)[1:] == (None, None)


def test_doc_and_sentence_scoring_without_labels_in_forward_pass():
    def features(ids):
        scores = np.zeros((len(ids), 3))
        scores[:, 2] = 1
        return scores, np.zeros(len(ids))

    crf = {"W": np.eye(3), "alpha": [0] * 3, "delta": [0] * 3, "lambda": 0, "gamma": 0, "l_min": 1}
    model = SimpleNamespace(
        tokenizer=CharacterTokenizer(),
        features=features,
        features_many=lambda rows: list(map(features, rows)),
        crf=crf,
    )
    result = detect(model, PROSE, assume_english=True)
    assert result["verdict"] == "AI" and result["ai_share"] == 1
    assert detect(model, "Too few words.")["verdict"] is None
    docs = [
        dict(
            split="test",
            origin="output",
            document_id=k,
            text=PROSE,
            spans=[dict(start=0, end=len(PROSE), label=k)],
        )
        for k in ("H", "AG")
    ]
    left, right = score_batch(model, Preprocessor(), docs)
    assert left["score"] == right["score"] == 1
    assert left["sentence_confusion"][2] == right["sentence_confusion"][10] > 0


def test_rotation_and_hash_check():
    p = Preprocessor()
    a = PROSE.index("I had")
    row = dict(
        document_id="x",
        text=PROSE,
        origin="output",
        spans=[dict(start=0, end=a, label="H"), dict(start=a, end=len(PROSE), label="AG")],
    )
    views = crops_for(row, p, set())
    assert views
    plan = dict(seed="0", crops=views)
    _, visits = prepare_document(row, plan, CharacterTokenizer(), p, len(views) + 1)
    assert [v[2] for v in visits] == [False] + [True] * len(views)
    views[0]["sha256"] = digest("changed")
    with pytest.raises(ValueError, match="Invalid crop"):
        prepare_document(row, plan, CharacterTokenizer(), p, 2)


@pytest.mark.parametrize("file", ["ettin-400m.yaml", "qwen-0.8b.yaml"])
def test_recipes_and_plateau(file):
    cfg = Recipe.load(ROOT / "configs" / file)
    assert cfg.batch_size == 32 and cfg.crop_epochs == 2
    assert not plateau([0.81, 0.82], cfg)
    assert plateau([0.81, 0.8101, 0.8102], cfg)
    short = Recipe.load(ROOT / "configs" / file, smoke=True)
    assert short.crop_epochs == short.schedule_epochs == 1


def test_cpu_resume_restores_rng_weights_and_optimizer(tmp_path):
    model = torch.nn.Linear(1, 1)
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)
    model(torch.ones(1, 1)).sum().backward()
    opt.step()
    before = model.weight.detach().clone()
    device = torch.device("cpu")
    save_progress(tmp_path / "state", model, opt, device, epoch=2)
    sample = torch.rand(6)
    clone = torch.nn.Linear(1, 1)
    optimizer = torch.optim.AdamW(clone.parameters())
    state = resume(tmp_path / "state", clone, optimizer, device)
    assert torch.equal(clone.weight, before) and torch.equal(torch.rand(6), sample)
    assert state == {"epoch": 2} and optimizer.param_groups[0]["lr"] == 0.01


def test_unsupported_language_declines_without_forward_or_download(monkeypatch):
    seen = []

    def vote(text):
        seen.append(text)
        return "non_english"

    monkeypatch.setattr("anagram.detector.inference.document_language", vote)
    result = detect(SimpleNamespace(tokenizer=CharacterTokenizer()), PROSE)
    assert seen == [PROSE]
    assert result["status"] == "unsupported_language"
    assert result["language"] == "non_english"
    assert result["verdict"] is None and result["ai_share"] is None
    assert result["passages"] == []


def test_language_model_checksum_and_offline_handling(monkeypatch, tmp_path):
    from huggingface_hub import constants

    from anagram.detector.language import _model

    path = tmp_path / "lid.bin"
    path.write_bytes(b"wrong edition")
    monkeypatch.setenv("ANAGRAM_LID_MODEL", str(path))
    with pytest.raises(ValueError, match="Unexpected language"):
        _model()
    monkeypatch.delenv("ANAGRAM_LID_MODEL")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # Path.home() on Windows
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    with pytest.raises(FileNotFoundError, match="assume-english"):
        _model()


def test_language_voting(monkeypatch):
    from anagram.detector import language

    assert len(language._windows("x" * 1500)) == 5
    assert language.document_language("123") == "uncertain"
    monkeypatch.setattr(language, "_windows", lambda _: ["en", "fr"])
    monkeypatch.setattr(
        language, "_score", lambda x: ("english" if x == "en" else "non_english", False)
    )
    assert language.document_language("text") == "mixed"
