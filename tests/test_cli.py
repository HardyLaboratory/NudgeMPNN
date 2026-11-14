"""The command line, including what it refuses to do."""

import json

import numpy as np
import pytest

from nudgempnn.cli import main


def test_bias_writes_a_jsonl_file(complex_pdb, tmp_path, capsys):
    out = tmp_path / "bias.jsonl"
    code = main(["bias", "--pdb", str(complex_pdb), "--design-chain", "A",
                 "--terms", "hyd,ox", "--out", str(out)])
    assert code == 0
    assert out.exists()
    entry = json.loads(out.read_text().strip())
    assert len(entry["design"]["A"]) == 22
    err = capsys.readouterr().err
    assert "chain A: 22 residues" in err
    assert "logit units or more" in err
    assert "wrote" in err


def test_bias_writes_an_npy_for_colabdesign(complex_pdb, tmp_path):
    out = tmp_path / "bias.npy"
    code = main(["bias", "--pdb", str(complex_pdb), "--design-chain", "A",
                 "--format", "colabdesign", "--out", str(out), "--quiet"])
    assert code == 0
    assert np.load(out).shape == (22, 20)


def test_the_running_band_is_refused_with_an_explanation(complex_pdb, tmp_path,
                                                         capsys):
    """The honest failure the split forces: chg and mot cannot be a file."""
    out = tmp_path / "bias.jsonl"
    code = main(["bias", "--pdb", str(complex_pdb), "--design-chain", "A",
                 "--terms", "hyd,chg", "--out", str(out)])
    assert code == 2
    assert not out.exists()
    err = capsys.readouterr().err
    assert "cannot go in a bias file" in err
    assert "nudgeMPNN[sampler]" in err
    assert "--terms hyd" in err


def test_the_motif_term_is_refused_too(complex_pdb, tmp_path, capsys):
    out = tmp_path / "bias.jsonl"
    code = main(["bias", "--pdb", str(complex_pdb), "--design-chain", "A",
                 "--terms", "hyd,mot", "--out", str(out)])
    assert code == 2
    assert "mot" in capsys.readouterr().err


def test_all_zero_weights_are_refused_rather_than_writing_nothing(
        complex_pdb, tmp_path, capsys):
    out = tmp_path / "bias.jsonl"
    code = main(["bias", "--pdb", str(complex_pdb), "--design-chain", "A",
                 "--terms", "hyd", "--weight", "hyd=0", "--out", str(out)])
    assert code == 2
    assert "weight 0" in capsys.readouterr().err


def test_a_weight_override_changes_the_numbers(complex_pdb, tmp_path):
    small = tmp_path / "small.npy"
    big = tmp_path / "big.npy"
    for path, weight in ((small, "1.0"), (big, "3.0")):
        main(["bias", "--pdb", str(complex_pdb), "--design-chain", "A",
              "--terms", "hyd", "--weight", f"hyd={weight}",
              "--format", "colabdesign", "--out", str(path), "--quiet"])
    np.testing.assert_allclose(np.load(big), 3.0 * np.load(small), atol=1e-5)


def test_monomer_turns_the_interface_mask_off(complex_pdb, tmp_path):
    paired = tmp_path / "paired.npy"
    monomer = tmp_path / "monomer.npy"
    main(["bias", "--pdb", str(complex_pdb), "--design-chain", "A",
          "--terms", "hyd", "--format", "colabdesign", "--out", str(paired),
          "--quiet"])
    main(["bias", "--pdb", str(complex_pdb), "--design-chain", "A", "--monomer",
          "--terms", "hyd", "--format", "colabdesign", "--out", str(monomer),
          "--quiet"])
    assert np.abs(np.load(monomer)).sum() > np.abs(np.load(paired)).sum()


def test_a_report_can_be_written_alongside(complex_pdb, tmp_path):
    out = tmp_path / "bias.jsonl"
    report = tmp_path / "report.tsv"
    main(["bias", "--pdb", str(complex_pdb), "--design-chain", "A",
          "--out", str(out), "--report", str(report), "--quiet"])
    assert report.exists()
    assert len(report.read_text().strip().splitlines()) == 23


def test_an_unknown_term_is_refused_by_the_parser(complex_pdb, tmp_path):
    with pytest.raises(SystemExit):
        main(["bias", "--pdb", str(complex_pdb), "--design-chain", "A",
              "--terms", "solubility", "--out", str(tmp_path / "x.jsonl")])


def test_a_bad_weight_spec_is_refused(complex_pdb, tmp_path):
    with pytest.raises(SystemExit, match="TERM=VALUE"):
        main(["bias", "--pdb", str(complex_pdb), "--design-chain", "A",
              "--weight", "hyd", "--out", str(tmp_path / "x.jsonl")])


def test_terms_lists_the_four_and_says_which_tier(capsys):
    assert main(["terms"]) == 0
    out = capsys.readouterr().out
    for term in ("hyd", "ox", "chg", "mot"):
        assert term in out
    assert "3" in out and "2" in out
    assert "patched sampler" in out


def test_score_on_a_sequence(capsys):
    assert main(["score", "--seq", "MKWLLEAVRKSGMWDNGTKEEL"]) == 0
    data = json.loads(capsys.readouterr().out)["sequence"]
    assert data["methionine"] == 2
    assert data["deamidation"] == 1


def test_score_on_a_pdb_chain(complex_pdb, capsys):
    assert main(["score", "--pdb", str(complex_pdb), "--chain", "A"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert set(data) == {"A"}
    assert data["A"]["length"] == 22


def test_sample_says_what_to_install_when_the_sampler_is_absent(
        complex_pdb, capsys, monkeypatch):
    pytest.importorskip("numpy")
    try:
        import colabdesign  # noqa: F401
    except ImportError:
        code = main(["sample", "--pdb", str(complex_pdb),
                     "--design-chain", "A", "--terms", "hyd"])
        assert code == 2
        assert "nudgeMPNN[sampler]" in capsys.readouterr().err
    else:
        pytest.skip("ColabDesign is installed, so the import succeeds")


def test_version_is_reported():
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
