from pathlib import Path

import pytest
import retrocast.io
from pydantic import ValidationError
from retrocast import Benchmark, StockTerminationConstraint, Target
from retrocast.chem import get_inchi_key
from retrocast.typing import SmilesStr

from icariadne.evaluation.config import (
    BeamSearchConfig,
    CheckpointInfo,
    CheckpointSelectionConfig,
    EvalConfig,
    _apply_bounds,
    _select_closest,
    _select_interval,
)
from icariadne.exceptions import ConfigurationError, FileIOError


@pytest.fixture
def mock_logbook_dir(tmp_path: Path) -> Path:
    """creates a mock logbook directory with checkpoints for testing."""
    logbook_dir = tmp_path / "dms-v2-test-run"
    checkpoints_dir = logbook_dir / "training" / "checkpoints"
    checkpoints_dir.mkdir(parents=True)

    # create some checkpoint directories with the 'tokens_' naming
    (checkpoints_dir / "tokens_1000").mkdir()
    (checkpoints_dir / "tokens_2000").mkdir()
    (checkpoints_dir / "tokens_3000").mkdir()
    (checkpoints_dir / "not_a_checkpoint").mkdir()  # should be ignored

    # create a dummy training config
    (logbook_dir / "config.yaml").touch()

    return logbook_dir


@pytest.fixture
def mock_logbook_dir_many_checkpoints(tmp_path: Path) -> Path:
    """creates a mock logbook directory with realistic checkpoint token counts.

    simulates checkpoints saved at ~100M token intervals with natural variation,
    similar to real training runs where checkpoints don't land on exact round numbers.
    """
    logbook_dir = tmp_path / "dms-v2-realistic-run"
    checkpoints_dir = logbook_dir / "training" / "checkpoints"
    checkpoints_dir.mkdir(parents=True)

    # realistic token counts (similar to actual training data)
    # roughly every 100M tokens with natural variation
    token_counts = [
        100_006_612,  # ~0.1B
        200_021_544,  # ~0.2B
        300_409_201,  # ~0.3B
        400_183_673,  # ~0.4B
        500_249_748,  # ~0.5B
        600_060_645,  # ~0.6B
        700_196_787,  # ~0.7B
        800_257_422,  # ~0.8B
        900_445_848,  # ~0.9B
        1_000_148_934,  # ~1.0B
        1_100_367_910,  # ~1.1B
        1_200_228_556,  # ~1.2B
        1_300_223_928,  # ~1.3B
        1_400_158_836,  # ~1.4B
        1_500_035_929,  # ~1.5B
        1_600_035_340,  # ~1.6B
        1_700_410_457,  # ~1.7B
        1_800_281_115,  # ~1.8B
        1_900_291_558,  # ~1.9B
        2_000_260_358,  # ~2.0B
    ]

    for tokens in token_counts:
        (checkpoints_dir / f"tokens_{tokens}").mkdir()

    (checkpoints_dir / "not_a_checkpoint").mkdir()  # should be ignored
    (logbook_dir / "config.yaml").touch()

    return logbook_dir


@pytest.fixture
def mock_logbook_dir_full_run(tmp_path: Path) -> Path:
    """creates a mock logbook directory with a full 20B token training run.

    uses actual checkpoint naming from a real training run - token counts are
    never clean multiples, they reflect actual batch boundaries during training.
    this fixture has 200 checkpoints from ~100M to ~20B tokens.
    """
    logbook_dir = tmp_path / "dms-v2-full-run"
    checkpoints_dir = logbook_dir / "training" / "checkpoints"
    checkpoints_dir.mkdir(parents=True)

    # actual token counts from a real training run (never clean multiples)
    # fmt: off
    token_counts = [
        100_006_612, 200_021_544, 300_409_201, 400_183_673, 500_249_748,
        600_060_645, 700_196_787, 800_257_422, 900_445_848, 1_000_148_934,
        1_100_367_910, 1_200_228_556, 1_300_223_928, 1_400_158_836, 1_500_035_929,
        1_600_035_340, 1_700_410_457, 1_800_281_115, 1_900_291_558, 2_000_260_358,
        2_100_212_435, 2_200_198_725, 2_300_360_364, 2_400_293_894, 2_500_415_033,
        2_600_340_722, 2_700_360_752, 2_800_006_914, 2_900_007_855, 3_000_293_069,
        3_100_120_043, 3_200_277_025, 3_300_010_809, 3_400_115_937, 3_500_369_339,
        3_600_279_068, 3_700_321_527, 3_800_531_079, 3_900_345_366, 4_000_458_207,
        4_100_347_049, 4_200_259_887, 4_300_426_150, 4_400_014_637, 4_500_234_952,
        4_600_222_462, 4_700_409_619, 4_800_085_145, 4_900_133_285, 5_000_066_406,
        5_100_098_496, 5_200_230_515, 5_300_175_501, 5_400_252_056, 5_500_455_832,
        5_600_159_839, 5_700_409_034, 5_800_035_283, 5_900_297_854, 6_000_070_301,
        6_100_359_122, 6_200_186_385, 6_300_078_526, 6_400_141_445, 6_500_135_607,
        6_600_358_597, 6_700_104_834, 6_800_296_487, 6_900_380_783, 7_000_081_689,
        7_100_242_311, 7_200_393_064, 7_300_046_873, 7_400_116_652, 7_500_096_713,
        7_600_221_554, 7_700_059_148, 7_800_139_409, 7_900_154_061, 8_000_116_783,
        8_100_283_213, 8_200_056_759, 8_300_132_013, 8_400_245_549, 8_500_248_619,
        8_600_425_443, 8_700_382_753, 8_800_132_529, 8_900_299_670, 9_000_311_635,
        9_100_245_683, 9_200_111_667, 9_300_200_465, 9_400_183_677, 9_500_017_779,
        9_600_347_748, 9_700_399_255, 9_800_278_485, 9_900_303_676, 10_000_407_488,
        10_100_221_453, 10_200_367_173, 10_300_018_729, 10_400_021_284, 10_500_157_817,
        10_600_120_340, 10_700_002_671, 10_800_230_872, 10_900_007_220, 11_000_020_630,
        11_100_478_118, 11_200_325_172, 11_300_125_455, 11_400_080_771, 11_500_061_385,
        11_600_233_162, 11_700_189_239, 11_800_177_981, 11_900_294_335, 12_000_345_967,
        12_100_248_513, 12_200_151_029, 12_300_190_366, 12_400_047_478, 12_500_214_121,
        12_600_023_076, 12_700_114_607, 12_800_209_815, 12_900_018_848, 13_000_322_353,
        13_100_250_622, 13_200_135_869, 13_300_295_178, 13_400_266_738, 13_500_176_080,
        13_600_136_237, 13_700_385_899, 13_800_002_696, 13_900_284_106, 14_000_176_688,
        14_100_284_543, 14_200_263_342, 14_300_289_244, 14_400_048_809, 14_500_062_558,
        14_600_178_126, 14_700_022_913, 14_800_149_149, 14_900_095_611, 15_000_309_446,
        15_100_056_635, 15_200_067_656, 15_300_149_199, 15_400_060_715, 15_500_221_395,
        15_600_207_577, 15_700_074_815, 15_800_339_394, 15_900_254_702, 16_000_179_179,
        16_100_223_781, 16_200_074_730, 16_300_229_737, 16_400_227_443, 16_500_250_840,
        16_600_101_436, 16_700_098_367, 16_800_313_269, 16_900_204_415, 17_000_017_631,
        17_100_185_067, 17_200_304_708, 17_300_093_451, 17_400_054_700, 17_500_409_982,
        17_600_490_821, 17_700_232_504, 17_800_047_674, 17_900_185_026, 18_000_464_484,
        18_100_286_135, 18_200_094_947, 18_300_366_597, 18_400_382_373, 18_500_076_290,
        18_600_030_998, 18_700_074_463, 18_800_441_104, 18_900_072_991, 19_000_168_249,
        19_100_427_997, 19_200_061_344, 19_300_227_054, 19_400_198_520, 19_500_105_426,
        19_600_413_638, 19_700_345_400, 19_800_197_941, 19_900_187_746,
    ]
    # fmt: on

    for tokens in token_counts:
        (checkpoints_dir / f"tokens_{tokens}").mkdir()

    (checkpoints_dir / "not_a_checkpoint").mkdir()  # should be ignored
    (logbook_dir / "config.yaml").touch()

    return logbook_dir


@pytest.fixture
def mock_benchmark_file(tmp_path: Path) -> Path:
    """creates a minimal benchmark with a conventionally located stock file."""
    benchmark_dir = tmp_path / "1-benchmarks" / "definitions"
    stocks_dir = tmp_path / "1-benchmarks" / "stocks"
    benchmark_dir.mkdir(parents=True)
    stocks_dir.mkdir(parents=True)

    benchmark_file = benchmark_dir / "benchmark.json.gz"
    stock_file = stocks_dir / "buyables-stock.csv.gz"
    retrocast.io.save_json_gz(["CCO"], stock_file)
    retrocast.io.save_benchmark(
        Benchmark(
            name="benchmark",
            targets={
                "target-1": Target(
                    id="target-1",
                    smiles=SmilesStr("CCO"),
                    inchikey=get_inchi_key("CCO"),
                    acceptable_routes=[],
                )
            },
            default_constraints=[StockTerminationConstraint(stock="buyables-stock")],
        ),
        benchmark_file,
    )
    return benchmark_file


@pytest.fixture
def mock_stock_file(tmp_path: Path) -> Path:
    """creates a mock stock file."""
    stock_file = tmp_path / "stock.txt"
    stock_file.touch()
    return stock_file


# --- BeamSearchConfig tests ---


@pytest.mark.unit
def test_beam_search_config_valid():
    # 1. arrange
    config_dict = {"beam_size": 10, "max_new_tokens": 100, "length_penalty": 0.8}

    # 2. act
    config = BeamSearchConfig.model_validate(config_dict)

    # 3. assert
    assert config.beam_size == 10
    assert config.max_new_tokens == 100
    assert config.length_penalty == 0.8


@pytest.mark.unit
def test_beam_search_config_default_length_penalty():
    # 1. arrange
    config_dict = {"beam_size": 5, "max_new_tokens": 50}

    # 2. act
    config = BeamSearchConfig.model_validate(config_dict)

    # 3. assert
    assert config.length_penalty == 0.5  # default value


@pytest.mark.unit
def test_beam_search_config_dynamic_beam_valid():
    config = BeamSearchConfig.model_validate(
        {
            "beam_size": 50,
            "max_new_tokens": 1200,
            "prune_after_tokens": 48,
            "continuation_beam_size": 10,
            "batch_size": 4,
            "profile_generation": True,
        }
    )

    assert config.final_beam_size == 10
    assert config.search_label == "beam=50-prune48-to10"
    assert config.profile_generation is True


@pytest.mark.unit
def test_beam_search_config_dynamic_beam_requires_cutoff():
    with pytest.raises(ValidationError, match="prune_after_tokens is required"):
        BeamSearchConfig.model_validate({"beam_size": 50, "max_new_tokens": 1200, "continuation_beam_size": 10})


@pytest.mark.unit
def test_beam_search_config_dynamic_beam_rejects_larger_continuation():
    with pytest.raises(ValidationError, match="continuation_beam_size cannot exceed beam_size"):
        BeamSearchConfig.model_validate(
            {
                "beam_size": 10,
                "max_new_tokens": 1200,
                "prune_after_tokens": 48,
                "continuation_beam_size": 50,
            }
        )


@pytest.mark.unit
def test_beam_search_config_invalid_beam_size():
    # 1. arrange
    bad_config = {"beam_size": 0, "max_new_tokens": 100}

    # 2. act & 3. assert
    with pytest.raises(ValidationError):
        BeamSearchConfig.model_validate(bad_config)


@pytest.mark.unit
def test_beam_search_config_invalid_max_new_tokens():
    # 1. arrange
    bad_config = {"beam_size": 5, "max_new_tokens": -10}

    # 2. act & 3. assert
    with pytest.raises(ValidationError):
        BeamSearchConfig.model_validate(bad_config)


# --- CheckpointSelectionConfig tests ---


@pytest.mark.unit
def test_checkpoint_selection_config_mode_specific_requires_tokens():
    # 1. arrange & 2. act & 3. assert
    with pytest.raises(ValidationError, match="mode 'specific' requires a non-empty list for 'tokens'"):
        CheckpointSelectionConfig(mode="specific")


@pytest.mark.unit
def test_checkpoint_selection_config_mode_sweep_requires_every_n():
    # 1. arrange & 2. act & 3. assert
    with pytest.raises(ValidationError, match="mode 'sweep' requires a positive integer for 'every_n'"):
        CheckpointSelectionConfig(mode="sweep")


@pytest.mark.unit
def test_checkpoint_selection_config_mode_closest_requires_tokens():
    # 1. arrange & 2. act & 3. assert
    with pytest.raises(ValidationError, match="mode 'closest' requires a non-empty list for 'tokens'"):
        CheckpointSelectionConfig(mode="closest")


@pytest.mark.unit
def test_checkpoint_selection_config_mode_interval_requires_token_interval():
    # 1. arrange & 2. act & 3. assert
    with pytest.raises(ValidationError, match="mode 'interval' requires 'token_interval'"):
        CheckpointSelectionConfig(mode="interval")


@pytest.mark.unit
def test_checkpoint_selection_config_valid_modes():
    # 1. arrange & 2. act & 3. assert
    assert CheckpointSelectionConfig(mode="specific", tokens=[1000])
    assert CheckpointSelectionConfig(mode="closest", tokens=[1000])
    assert CheckpointSelectionConfig(mode="sweep", every_n=2)
    assert CheckpointSelectionConfig(mode="latest")
    assert CheckpointSelectionConfig(mode="interval", token_interval=1000)
    assert CheckpointSelectionConfig(mode="interval", token_interval=0.25e9)  # float interval


@pytest.mark.unit
def test_checkpoint_selection_config_default_mode_is_latest():
    # 1. arrange & 2. act
    config = CheckpointSelectionConfig()

    # 3. assert
    assert config.mode == "latest"


@pytest.mark.unit
def test_checkpoint_selection_config_min_max_tokens_default_none():
    # 1. arrange & 2. act
    config = CheckpointSelectionConfig()

    # 3. assert
    assert config.min_tokens is None
    assert config.max_tokens is None


@pytest.mark.unit
def test_checkpoint_selection_config_min_max_tokens_accepts_int():
    # 1. arrange & 2. act
    config = CheckpointSelectionConfig(min_tokens=1_000_000_000, max_tokens=5_000_000_000)

    # 3. assert
    assert config.min_tokens == 1_000_000_000
    assert config.max_tokens == 5_000_000_000


@pytest.mark.unit
def test_checkpoint_selection_config_min_max_tokens_casts_float_to_int():
    # 1. arrange - users often specify bounds as 1e9, 5e9, etc.
    # 2. act
    config = CheckpointSelectionConfig(min_tokens=1e9, max_tokens=5e9)

    # 3. assert - should be cast to int
    assert config.min_tokens == 1_000_000_000
    assert config.max_tokens == 5_000_000_000
    assert isinstance(config.min_tokens, int)
    assert isinstance(config.max_tokens, int)


@pytest.mark.unit
def test_checkpoint_selection_config_tokens_casts_string_scientific_notation():
    """users often specify tokens as '9.2e9' in YAML/JSON configs."""
    # 1. arrange - string scientific notation as would come from YAML parsing
    # 2. act
    config = CheckpointSelectionConfig(mode="closest", tokens=["9.2e9", "4.4e9", "15.6e9"])  # type: ignore

    # 3. assert - should be cast to int
    assert config.tokens == [9_200_000_000, 4_400_000_000, 15_600_000_000]
    assert config.tokens is not None  # narrow type for ty
    assert all(isinstance(t, int) for t in config.tokens)


@pytest.mark.unit
def test_checkpoint_selection_config_min_max_tokens_casts_string_scientific_notation():
    """users often specify bounds as '1e9', '5e9' in YAML/JSON configs."""
    # 1. arrange - string scientific notation as would come from YAML parsing
    # 2. act
    config = CheckpointSelectionConfig(min_tokens="1e9", max_tokens="5e9")  # type: ignore

    # 3. assert - should be cast to int
    assert config.min_tokens == 1_000_000_000
    assert config.max_tokens == 5_000_000_000
    assert isinstance(config.min_tokens, int)
    assert isinstance(config.max_tokens, int)


@pytest.mark.unit
def test_checkpoint_selection_config_min_tokens_only():
    # 1. arrange & 2. act
    config = CheckpointSelectionConfig(min_tokens=5e9)

    # 3. assert
    assert config.min_tokens == 5_000_000_000
    assert config.max_tokens is None


@pytest.mark.unit
def test_checkpoint_selection_config_max_tokens_only():
    # 1. arrange & 2. act
    config = CheckpointSelectionConfig(max_tokens=10e9)

    # 3. assert
    assert config.min_tokens is None
    assert config.max_tokens == 10_000_000_000


@pytest.mark.unit
def test_checkpoint_selection_config_bounds_with_all_modes():
    # 1. arrange & 2. act & 3. assert - bounds should work with any mode
    assert CheckpointSelectionConfig(mode="latest", min_tokens=1e9, max_tokens=5e9)
    assert CheckpointSelectionConfig(mode="specific", tokens=[1000], min_tokens=1e9)
    assert CheckpointSelectionConfig(mode="closest", tokens=[1000], max_tokens=5e9)
    assert CheckpointSelectionConfig(mode="sweep", every_n=2, min_tokens=1e9, max_tokens=5e9)
    assert CheckpointSelectionConfig(mode="interval", token_interval=1e9, min_tokens=2e9)


# --- CheckpointInfo tests ---


@pytest.mark.unit
def test_checkpoint_info_creation():
    # 1. arrange
    path = Path("/some/path/tokens_5000")

    # 2. act
    info = CheckpointInfo(path=path, tokens=5000)

    # 3. assert
    assert info.path == path
    assert info.tokens == 5000


# --- _select_interval tests ---


@pytest.mark.unit
def test_select_interval_empty_input():
    # 1. arrange
    available: list[CheckpointInfo] = []

    # 2. act
    result = _select_interval(available, interval=1000)

    # 3. assert
    assert result == []


@pytest.mark.unit
def test_select_interval_snaps_to_grid():
    # 1. arrange - checkpoints at ~100M intervals with natural variation
    available = [
        CheckpointInfo(path=Path("/ckpt/tokens_100006612"), tokens=100_006_612),
        CheckpointInfo(path=Path("/ckpt/tokens_200021544"), tokens=200_021_544),
        CheckpointInfo(path=Path("/ckpt/tokens_300409201"), tokens=300_409_201),
        CheckpointInfo(path=Path("/ckpt/tokens_400183673"), tokens=400_183_673),
        CheckpointInfo(path=Path("/ckpt/tokens_500249748"), tokens=500_249_748),
    ]

    # 2. act - select with 200M interval (grid: 200M, 400M)
    result = _select_interval(available, interval=200_000_000)

    # 3. assert - should snap to closest checkpoints at grid points and include latest
    assert len(result) == 3
    # grid point 200M -> closest is 200_021_544
    # grid point 400M -> closest is 400_183_673
    assert result[0].tokens == 200_021_544
    assert result[1].tokens == 400_183_673
    assert result[2].tokens == 500_249_748


@pytest.mark.unit
def test_select_interval_deduplicates_when_multiple_grid_points_snap_to_same_checkpoint():
    # 1. arrange - sparse checkpoints where multiple grid points snap to same one
    available = [
        CheckpointInfo(path=Path("/ckpt/tokens_100000000"), tokens=100_000_000),
        CheckpointInfo(path=Path("/ckpt/tokens_500000000"), tokens=500_000_000),
    ]

    # 2. act - grid at 100M intervals would have points at 100M, 200M, 300M, 400M, 500M
    # but 200M, 300M, 400M all snap to either 100M or 500M
    result = _select_interval(available, interval=100_000_000)

    # 3. assert - should deduplicate
    assert len(result) == 2
    assert result[0].tokens == 100_000_000
    assert result[1].tokens == 500_000_000


@pytest.mark.unit
def test_select_interval_with_float_interval():
    # 1. arrange
    available = [
        CheckpointInfo(path=Path("/ckpt/tokens_250000000"), tokens=250_000_000),
        CheckpointInfo(path=Path("/ckpt/tokens_500000000"), tokens=500_000_000),
        CheckpointInfo(path=Path("/ckpt/tokens_750000000"), tokens=750_000_000),
        CheckpointInfo(path=Path("/ckpt/tokens_1000000000"), tokens=1_000_000_000),
    ]

    # 2. act - use float interval 0.25B
    result = _select_interval(available, interval=0.25e9)

    # 3. assert - should select all checkpoints as they align with 0.25B grid
    assert len(result) == 4
    assert [ci.tokens for ci in result] == [250_000_000, 500_000_000, 750_000_000, 1_000_000_000]


@pytest.mark.unit
def test_select_interval_large_interval_exceeds_max_tokens():
    # 1. arrange - checkpoints up to 500M
    available = [
        CheckpointInfo(path=Path("/ckpt/tokens_100000000"), tokens=100_000_000),
        CheckpointInfo(path=Path("/ckpt/tokens_200000000"), tokens=200_000_000),
        CheckpointInfo(path=Path("/ckpt/tokens_500000000"), tokens=500_000_000),
    ]

    # 2. act - interval of 1B means first grid point is 1B, which is > max tokens
    # but 10% buffer allows 500M to be selected as closest to 1B grid point
    result = _select_interval(available, interval=1_000_000_000)

    # 3. assert - even without a grid point in range, interval mode includes latest
    assert len(result) == 1
    assert result[0].tokens == 500_000_000


@pytest.mark.unit
def test_select_interval_buffer_allows_slightly_off_grid_final_checkpoint():
    # 1. arrange - checkpoint at 950M, close to 1B grid point
    available = [
        CheckpointInfo(path=Path("/ckpt/tokens_500000000"), tokens=500_000_000),
        CheckpointInfo(path=Path("/ckpt/tokens_950000000"), tokens=950_000_000),
    ]

    # 2. act - 500M interval, grid points at 500M, 1B
    # 1B is within 10% buffer of 950M max (950M + 50M = 1B)
    result = _select_interval(available, interval=500_000_000)

    # 3. assert
    assert len(result) == 2
    assert result[0].tokens == 500_000_000
    assert result[1].tokens == 950_000_000  # closest to 1B grid point


@pytest.mark.unit
def test_select_interval_includes_latest_when_final_checkpoint_is_past_buffer():
    # 1. arrange - final checkpoint is near 20B, but outside the 10% buffer for a 2B interval
    available = [
        CheckpointInfo(path=Path("/ckpt/tokens_18000285412"), tokens=18_000_285_412),
        CheckpointInfo(path=Path("/ckpt/tokens_19750317800"), tokens=19_750_317_800),
    ]

    # 2. act
    result = _select_interval(available, interval=2_000_000_000)

    # 3. assert
    assert [ci.tokens for ci in result] == [18_000_285_412, 19_750_317_800]


@pytest.mark.unit
def test_select_interval_returns_sorted_by_tokens():
    # 1. arrange - note: _select_interval assumes pre-sorted input (done by _filter_checkpoints)
    # but we verify output is always sorted regardless
    available = [
        CheckpointInfo(path=Path("/ckpt/tokens_100000000"), tokens=100_000_000),
        CheckpointInfo(path=Path("/ckpt/tokens_200000000"), tokens=200_000_000),
        CheckpointInfo(path=Path("/ckpt/tokens_300000000"), tokens=300_000_000),
    ]

    # 2. act
    result = _select_interval(available, interval=100_000_000)

    # 3. assert - output should be sorted ascending
    assert [ci.tokens for ci in result] == [100_000_000, 200_000_000, 300_000_000]


# --- _select_closest tests ---


@pytest.mark.unit
def test_select_closest_empty_input():
    # 1. arrange
    available: list[CheckpointInfo] = []

    # 2. act
    result = _select_closest(available, targets=[1000, 2000])

    # 3. assert
    assert result == []


@pytest.mark.unit
def test_select_closest_finds_nearest_neighbors():
    # 1. arrange - checkpoints at realistic token counts
    available = [
        CheckpointInfo(path=Path("/ckpt/tokens_100006612"), tokens=100_006_612),
        CheckpointInfo(path=Path("/ckpt/tokens_200021544"), tokens=200_021_544),
        CheckpointInfo(path=Path("/ckpt/tokens_300409201"), tokens=300_409_201),
        CheckpointInfo(path=Path("/ckpt/tokens_400183673"), tokens=400_183_673),
        CheckpointInfo(path=Path("/ckpt/tokens_500249748"), tokens=500_249_748),
    ]

    # 2. act - request targets that don't exist exactly
    result = _select_closest(available, targets=[100_000_000, 250_000_000, 500_000_000])

    # 3. assert - should snap to nearest neighbors
    assert len(result) == 3
    # 100M target -> 100_006_612 (closest)
    assert result[0].tokens == 100_006_612
    # 250M target -> 200_021_544 or 300_409_201? 250M is closer to 200M (50M diff) than 300M (50.4M diff)
    assert result[1].tokens == 200_021_544
    # 500M target -> 500_249_748
    assert result[2].tokens == 500_249_748


@pytest.mark.unit
def test_select_closest_deduplicates_when_targets_snap_to_same_checkpoint():
    # 1. arrange - sparse checkpoints
    available = [
        CheckpointInfo(path=Path("/ckpt/tokens_100000000"), tokens=100_000_000),
        CheckpointInfo(path=Path("/ckpt/tokens_500000000"), tokens=500_000_000),
    ]

    # 2. act - targets 150M and 200M both closer to 100M than 500M
    result = _select_closest(available, targets=[150_000_000, 200_000_000, 450_000_000])

    # 3. assert - should deduplicate: 150M->100M, 200M->100M, 450M->500M
    assert len(result) == 2
    assert result[0].tokens == 100_000_000
    assert result[1].tokens == 500_000_000


@pytest.mark.unit
def test_select_closest_returns_sorted_output():
    # 1. arrange
    available = [
        CheckpointInfo(path=Path("/ckpt/tokens_100000000"), tokens=100_000_000),
        CheckpointInfo(path=Path("/ckpt/tokens_300000000"), tokens=300_000_000),
        CheckpointInfo(path=Path("/ckpt/tokens_500000000"), tokens=500_000_000),
    ]

    # 2. act - targets in non-sorted order
    result = _select_closest(available, targets=[500_000_000, 100_000_000, 300_000_000])

    # 3. assert - output always sorted ascending by tokens
    assert [ci.tokens for ci in result] == [100_000_000, 300_000_000, 500_000_000]


@pytest.mark.unit
def test_select_closest_with_exact_match():
    # 1. arrange - target matches checkpoint exactly
    available = [
        CheckpointInfo(path=Path("/ckpt/tokens_100000000"), tokens=100_000_000),
        CheckpointInfo(path=Path("/ckpt/tokens_200000000"), tokens=200_000_000),
        CheckpointInfo(path=Path("/ckpt/tokens_300000000"), tokens=300_000_000),
    ]

    # 2. act
    result = _select_closest(available, targets=[200_000_000])

    # 3. assert - exact match should work
    assert len(result) == 1
    assert result[0].tokens == 200_000_000


@pytest.mark.unit
def test_select_closest_with_target_beyond_max():
    # 1. arrange
    available = [
        CheckpointInfo(path=Path("/ckpt/tokens_100000000"), tokens=100_000_000),
        CheckpointInfo(path=Path("/ckpt/tokens_200000000"), tokens=200_000_000),
    ]

    # 2. act - target far beyond available checkpoints
    result = _select_closest(available, targets=[1_000_000_000])

    # 3. assert - should snap to the closest (last) checkpoint
    assert len(result) == 1
    assert result[0].tokens == 200_000_000


@pytest.mark.unit
def test_select_closest_with_target_before_min():
    # 1. arrange
    available = [
        CheckpointInfo(path=Path("/ckpt/tokens_100000000"), tokens=100_000_000),
        CheckpointInfo(path=Path("/ckpt/tokens_200000000"), tokens=200_000_000),
    ]

    # 2. act - target before any available checkpoint
    result = _select_closest(available, targets=[50_000_000])

    # 3. assert - should snap to the closest (first) checkpoint
    assert len(result) == 1
    assert result[0].tokens == 100_000_000


@pytest.mark.unit
def test_select_closest_snaps_round_numbers_to_realistic_checkpoints():
    """the primary use case: use human-friendly round numbers like 1e9, 2e9
    that snap to actual checkpoints like tokens_1000148934, tokens_2000260358.
    """
    # 1. arrange - realistic checkpoint token counts (never exact round numbers)
    available = [
        CheckpointInfo(path=Path("/ckpt/tokens_1000148934"), tokens=1_000_148_934),
        CheckpointInfo(path=Path("/ckpt/tokens_2000260358"), tokens=2_000_260_358),
        CheckpointInfo(path=Path("/ckpt/tokens_3000293069"), tokens=3_000_293_069),
    ]

    # 2. act - user specifies nice round numbers
    result = _select_closest(available, targets=[int(1e9), int(2e9), int(3e9)])

    # 3. assert - snaps to actual checkpoints
    assert len(result) == 3
    assert result[0].tokens == 1_000_148_934  # 1e9 -> tokens_1000148934
    assert result[1].tokens == 2_000_260_358  # 2e9 -> tokens_2000260358
    assert result[2].tokens == 3_000_293_069  # 3e9 -> tokens_3000293069


# --- _apply_bounds tests ---


@pytest.mark.unit
def test_apply_bounds_empty_input():
    # 1. arrange
    available: list[CheckpointInfo] = []
    config = CheckpointSelectionConfig(min_tokens=1e9, max_tokens=5e9)

    # 2. act
    result = _apply_bounds(available, config)

    # 3. assert
    assert result == []


@pytest.mark.unit
def test_apply_bounds_no_bounds_returns_all():
    # 1. arrange
    available = [
        CheckpointInfo(path=Path("/ckpt/tokens_100006612"), tokens=100_006_612),
        CheckpointInfo(path=Path("/ckpt/tokens_500249748"), tokens=500_249_748),
        CheckpointInfo(path=Path("/ckpt/tokens_1000148934"), tokens=1_000_148_934),
    ]
    config = CheckpointSelectionConfig()  # no bounds

    # 2. act
    result = _apply_bounds(available, config)

    # 3. assert
    assert len(result) == 3
    assert [ci.tokens for ci in result] == [100_006_612, 500_249_748, 1_000_148_934]


@pytest.mark.unit
def test_apply_bounds_min_only():
    # 1. arrange - filter out checkpoints below 500M
    available = [
        CheckpointInfo(path=Path("/ckpt/tokens_100006612"), tokens=100_006_612),
        CheckpointInfo(path=Path("/ckpt/tokens_300409201"), tokens=300_409_201),
        CheckpointInfo(path=Path("/ckpt/tokens_500249748"), tokens=500_249_748),
        CheckpointInfo(path=Path("/ckpt/tokens_1000148934"), tokens=1_000_148_934),
    ]
    config = CheckpointSelectionConfig(min_tokens=500_000_000)

    # 2. act
    result = _apply_bounds(available, config)

    # 3. assert - only checkpoints >= 500M
    assert len(result) == 2
    assert result[0].tokens == 500_249_748
    assert result[1].tokens == 1_000_148_934


@pytest.mark.unit
def test_apply_bounds_max_only():
    # 1. arrange - filter out checkpoints above 500M
    available = [
        CheckpointInfo(path=Path("/ckpt/tokens_100006612"), tokens=100_006_612),
        CheckpointInfo(path=Path("/ckpt/tokens_300409201"), tokens=300_409_201),
        CheckpointInfo(path=Path("/ckpt/tokens_500249748"), tokens=500_249_748),
        CheckpointInfo(path=Path("/ckpt/tokens_1000148934"), tokens=1_000_148_934),
    ]
    config = CheckpointSelectionConfig(max_tokens=500_000_000)

    # 2. act
    result = _apply_bounds(available, config)

    # 3. assert - only checkpoints <= 500M
    assert len(result) == 2
    assert result[0].tokens == 100_006_612
    assert result[1].tokens == 300_409_201


@pytest.mark.unit
def test_apply_bounds_both_bounds():
    # 1. arrange - filter to [300M, 600M] window
    available = [
        CheckpointInfo(path=Path("/ckpt/tokens_100006612"), tokens=100_006_612),
        CheckpointInfo(path=Path("/ckpt/tokens_300409201"), tokens=300_409_201),
        CheckpointInfo(path=Path("/ckpt/tokens_500249748"), tokens=500_249_748),
        CheckpointInfo(path=Path("/ckpt/tokens_1000148934"), tokens=1_000_148_934),
    ]
    config = CheckpointSelectionConfig(min_tokens=300_000_000, max_tokens=600_000_000)

    # 2. act
    result = _apply_bounds(available, config)

    # 3. assert - only checkpoints in [300M, 600M]
    assert len(result) == 2
    assert result[0].tokens == 300_409_201
    assert result[1].tokens == 500_249_748


@pytest.mark.unit
def test_apply_bounds_inclusive_boundaries():
    # 1. arrange - checkpoints exactly at boundary values
    available = [
        CheckpointInfo(path=Path("/ckpt/tokens_100000000"), tokens=100_000_000),
        CheckpointInfo(path=Path("/ckpt/tokens_500000000"), tokens=500_000_000),
        CheckpointInfo(path=Path("/ckpt/tokens_1000000000"), tokens=1_000_000_000),
    ]
    config = CheckpointSelectionConfig(min_tokens=100_000_000, max_tokens=1_000_000_000)

    # 2. act
    result = _apply_bounds(available, config)

    # 3. assert - boundaries are inclusive
    assert len(result) == 3
    assert result[0].tokens == 100_000_000  # exactly at min
    assert result[2].tokens == 1_000_000_000  # exactly at max


@pytest.mark.unit
def test_apply_bounds_raises_when_no_checkpoints_in_range():
    # 1. arrange - bounds that exclude all checkpoints
    available = [
        CheckpointInfo(path=Path("/ckpt/tokens_100006612"), tokens=100_006_612),
        CheckpointInfo(path=Path("/ckpt/tokens_500249748"), tokens=500_249_748),
    ]
    config = CheckpointSelectionConfig(min_tokens=1e9, max_tokens=2e9)

    # 2. act & 3. assert
    with pytest.raises(ConfigurationError, match="no checkpoints found within bounds") as exc_info:
        _apply_bounds(available, config)
    assert exc_info.value.code == "config.checkpoint_bounds_exclude_all"


@pytest.mark.unit
def test_apply_bounds_error_message_shows_available_range():
    # 1. arrange
    available = [
        CheckpointInfo(path=Path("/ckpt/tokens_100006612"), tokens=100_006_612),
        CheckpointInfo(path=Path("/ckpt/tokens_500249748"), tokens=500_249_748),
    ]
    config = CheckpointSelectionConfig(min_tokens=1e9, max_tokens=2e9)

    # 2. act & 3. assert - error message should include available range
    with pytest.raises(ConfigurationError, match=r"available range: 100006612 to 500249748") as exc_info:
        _apply_bounds(available, config)
    assert exc_info.value.code == "config.checkpoint_bounds_exclude_all"
    assert exc_info.value.context == {
        "min_tokens": 1_000_000_000,
        "max_tokens": 2_000_000_000,
        "available_min_tokens": 100_006_612,
        "available_max_tokens": 500_249_748,
    }


@pytest.mark.unit
def test_apply_bounds_with_float_bounds():
    # 1. arrange - users often specify 1e9, 5e9 etc.
    available = [
        CheckpointInfo(path=Path("/ckpt/tokens_500249748"), tokens=500_249_748),
        CheckpointInfo(path=Path("/ckpt/tokens_1000148934"), tokens=1_000_148_934),
        CheckpointInfo(path=Path("/ckpt/tokens_2000260358"), tokens=2_000_260_358),
        CheckpointInfo(path=Path("/ckpt/tokens_5000066406"), tokens=5_000_066_406),
    ]
    config = CheckpointSelectionConfig(min_tokens=1e9, max_tokens=3e9)

    # 2. act
    result = _apply_bounds(available, config)

    # 3. assert - float bounds work correctly after int casting
    assert len(result) == 2
    assert result[0].tokens == 1_000_148_934
    assert result[1].tokens == 2_000_260_358


# --- EvalConfig tests ---


@pytest.mark.unit
def test_eval_config_valid(mock_logbook_dir: Path, mock_benchmark_file: Path):
    # 1. arrange
    config_dict = {
        "logbook_dir": str(mock_logbook_dir),
        "model_name_prefix": "dms-test",
        "eval_name_prefix": "bench-v1",
        "benchmark_path": str(mock_benchmark_file),
        "beam_search": {"beam_size": 5, "max_new_tokens": 50},
    }

    # 2. act
    config = EvalConfig.model_validate(config_dict)

    # 3. assert
    assert config.logbook_dir == mock_logbook_dir
    assert config.model_name_prefix == "dms-test"
    assert config.eval_name_prefix == "bench-v1"


@pytest.mark.unit
def test_eval_config_fails_on_missing_logbook_dir(tmp_path: Path, mock_benchmark_file: Path):
    # 1. arrange
    config_dict = {
        "logbook_dir": str(tmp_path / "non_existent_run"),
        "model_name_prefix": "dms-test",
        "eval_name_prefix": "bench-v1",
        "benchmark_path": str(mock_benchmark_file),
        "beam_search": {"beam_size": 5, "max_new_tokens": 50},
    }

    # 2. act & 3. assert
    with pytest.raises(ValidationError, match="logbook_dir does not exist"):
        EvalConfig.model_validate(config_dict)


@pytest.mark.unit
def test_eval_name_property(mock_logbook_dir: Path, mock_benchmark_file: Path):
    # 1. arrange
    config = EvalConfig(
        logbook_dir=mock_logbook_dir,
        model_name_prefix="dms-test",
        eval_name_prefix="mkt-cnv-160",
        benchmark_path=mock_benchmark_file,
        beam_search=BeamSearchConfig(beam_size=5, max_new_tokens=50),
    )

    # 2. act
    eval_name = config.eval_name

    # 3. assert
    assert eval_name == "mkt-cnv-160-prompt=T"  # default prompt_mode is T


@pytest.mark.unit
def test_retrocast_export_root_property(mock_logbook_dir: Path, mock_benchmark_file: Path):
    # 1. arrange
    config = EvalConfig(
        logbook_dir=mock_logbook_dir,
        model_name_prefix="dms-test",
        eval_name_prefix="bench-v1",
        benchmark_path=mock_benchmark_file,
        beam_search=BeamSearchConfig(beam_size=5, max_new_tokens=50),
    )

    # 2. act
    rc_root = config.retrocast_export_root

    # 3. assert - centralized location, doesn't include eval_name
    assert rc_root == mock_logbook_dir / "evaluations" / "retrocast_export"


@pytest.mark.unit
def test_model_config_path_property(mock_logbook_dir: Path, mock_benchmark_file: Path):
    # 1. arrange
    config = EvalConfig(
        logbook_dir=mock_logbook_dir,
        model_name_prefix="dms-test",
        eval_name_prefix="bench-v1",
        benchmark_path=mock_benchmark_file,
        beam_search=BeamSearchConfig(beam_size=5, max_new_tokens=50),
    )

    # 2. act
    model_config_path = config.model_config_path

    # 3. assert
    assert model_config_path == mock_logbook_dir / "config.yaml"


# --- resolve_checkpoints tests ---


@pytest.mark.unit
def test_resolve_checkpoints_latest_mode(mock_logbook_dir: Path, mock_benchmark_file: Path):
    # 1. arrange
    config = EvalConfig(
        logbook_dir=mock_logbook_dir,
        model_name_prefix="dms-test",
        eval_name_prefix="bench-v1",
        checkpoints=CheckpointSelectionConfig(mode="latest"),
        benchmark_path=mock_benchmark_file,
        beam_search=BeamSearchConfig(beam_size=5, max_new_tokens=50),
    )

    # 2. act
    resolved = config.resolve_checkpoints()

    # 3. assert
    assert len(resolved) == 1
    assert resolved[0].tokens == 3000
    assert resolved[0].path.name == "tokens_3000"


@pytest.mark.unit
def test_resolve_checkpoints_specific_mode(mock_logbook_dir: Path, mock_benchmark_file: Path):
    # 1. arrange
    config = EvalConfig(
        logbook_dir=mock_logbook_dir,
        model_name_prefix="dms-test",
        eval_name_prefix="bench-v1",
        checkpoints=CheckpointSelectionConfig(mode="specific", tokens=[1000, 3000, 9999]),
        benchmark_path=mock_benchmark_file,
        beam_search=BeamSearchConfig(beam_size=5, max_new_tokens=50),
    )

    # 2. act
    resolved = config.resolve_checkpoints()

    # 3. assert
    assert len(resolved) == 2  # 9999 doesn't exist
    assert {ci.tokens for ci in resolved} == {1000, 3000}
    assert resolved[0].tokens == 1000  # sorted
    assert resolved[1].tokens == 3000


@pytest.mark.unit
@pytest.mark.parametrize("reverse_checkpoints", [True, False])
def test_resolve_checkpoints_sweep_mode(mock_logbook_dir: Path, mock_benchmark_file: Path, reverse_checkpoints: bool):
    # 1. arrange
    config = EvalConfig(
        logbook_dir=mock_logbook_dir,
        model_name_prefix="dms-test",
        eval_name_prefix="bench-v1",
        checkpoints=CheckpointSelectionConfig(mode="sweep", every_n=2, reverse=reverse_checkpoints),
        benchmark_path=mock_benchmark_file,
        beam_search=BeamSearchConfig(beam_size=5, max_new_tokens=50),
    )

    # 2. act
    resolved = config.resolve_checkpoints()

    # 3. assert
    # checkpoints are 1000, 2000, 3000. every_n=2 should pick 1000 and 3000.
    assert len(resolved) == 2
    if reverse_checkpoints:
        assert resolved[0].tokens == 3000
        assert resolved[1].tokens == 1000
    else:
        assert resolved[0].tokens == 1000
        assert resolved[1].tokens == 3000


@pytest.mark.unit
def test_resolve_checkpoints_fails_on_missing_checkpoints_dir(tmp_path: Path, mock_benchmark_file: Path):
    # 1. arrange
    logbook_dir = tmp_path / "run_with_no_checkpoints"
    logbook_dir.mkdir()

    config = EvalConfig(
        logbook_dir=logbook_dir,
        model_name_prefix="dms-test",
        eval_name_prefix="bench-v1",
        benchmark_path=mock_benchmark_file,
        beam_search=BeamSearchConfig(beam_size=1, max_new_tokens=1),
    )

    # 2. act & 3. assert
    with pytest.raises(FileIOError, match="checkpoints directory not found") as exc_info:
        config.resolve_checkpoints()
    assert exc_info.value.code == "io.checkpoints_dir_not_found"
    assert exc_info.value.context == {"path": str(logbook_dir / "training" / "checkpoints")}


@pytest.mark.unit
def test_resolve_checkpoints_fails_on_empty_checkpoints_dir(tmp_path: Path, mock_benchmark_file: Path):
    # 1. arrange
    logbook_dir = tmp_path / "run_with_empty_checkpoints"
    checkpoints_dir = logbook_dir / "training" / "checkpoints"
    checkpoints_dir.mkdir(parents=True)

    config = EvalConfig(
        logbook_dir=logbook_dir,
        model_name_prefix="dms-test",
        eval_name_prefix="bench-v1",
        benchmark_path=mock_benchmark_file,
        beam_search=BeamSearchConfig(beam_size=1, max_new_tokens=1),
    )

    # 2. act & 3. assert
    with pytest.raises(FileIOError, match="no checkpoints found") as exc_info:
        config.resolve_checkpoints()
    assert exc_info.value.code == "io.checkpoints_not_found"
    assert exc_info.value.context == {"path": str(checkpoints_dir)}


@pytest.mark.unit
def test_resolve_checkpoints_interval_mode(mock_logbook_dir_many_checkpoints: Path, mock_benchmark_file: Path):
    # 1. arrange - use 500M interval on checkpoints from ~100M to ~2B
    config = EvalConfig(
        logbook_dir=mock_logbook_dir_many_checkpoints,
        model_name_prefix="dms-test",
        eval_name_prefix="bench-v1",
        checkpoints=CheckpointSelectionConfig(mode="interval", token_interval=500_000_000),
        benchmark_path=mock_benchmark_file,
        beam_search=BeamSearchConfig(beam_size=5, max_new_tokens=50),
    )

    # 2. act
    resolved = config.resolve_checkpoints()

    # 3. assert - grid points: 500M, 1B, 1.5B, 2B
    # should snap to closest checkpoints
    assert len(resolved) == 4
    # ~500M -> 500_249_748
    assert resolved[0].tokens == 500_249_748
    # ~1B -> 1_000_148_934
    assert resolved[1].tokens == 1_000_148_934
    # ~1.5B -> 1_500_035_929
    assert resolved[2].tokens == 1_500_035_929
    # ~2B -> 2_000_260_358
    assert resolved[3].tokens == 2_000_260_358


@pytest.mark.unit
def test_resolve_checkpoints_interval_mode_with_float_interval(
    mock_logbook_dir_many_checkpoints: Path, mock_benchmark_file: Path
):
    # 1. arrange - use 0.25B (250M) interval expressed as float
    config = EvalConfig(
        logbook_dir=mock_logbook_dir_many_checkpoints,
        model_name_prefix="dms-test",
        eval_name_prefix="bench-v1",
        checkpoints=CheckpointSelectionConfig(mode="interval", token_interval=0.25e9),
        benchmark_path=mock_benchmark_file,
        beam_search=BeamSearchConfig(beam_size=5, max_new_tokens=50),
    )

    # 2. act
    resolved = config.resolve_checkpoints()

    # 3. assert - grid points: 250M, 500M, 750M, 1B, 1.25B, 1.5B, 1.75B, 2B
    # should have 8 checkpoints snapped to these grid points
    assert len(resolved) == 8


@pytest.mark.unit
@pytest.mark.parametrize("reverse_checkpoints", [True, False])
def test_resolve_checkpoints_interval_mode_with_reverse(
    mock_logbook_dir_many_checkpoints: Path,
    mock_benchmark_file: Path,
    mock_stock_file: Path,
    reverse_checkpoints: bool,
):
    # 1. arrange
    config = EvalConfig(
        logbook_dir=mock_logbook_dir_many_checkpoints,
        model_name_prefix="dms-test",
        eval_name_prefix="bench-v1",
        checkpoints=CheckpointSelectionConfig(
            mode="interval", token_interval=1_000_000_000, reverse=reverse_checkpoints
        ),
        benchmark_path=mock_benchmark_file,
        beam_search=BeamSearchConfig(beam_size=5, max_new_tokens=50),
    )

    # 2. act
    resolved = config.resolve_checkpoints()

    # 3. assert - grid points: 1B, 2B
    assert len(resolved) == 2
    if reverse_checkpoints:
        assert resolved[0].tokens == 2_000_260_358  # ~2B first when reversed
        assert resolved[1].tokens == 1_000_148_934  # ~1B second
    else:
        assert resolved[0].tokens == 1_000_148_934  # ~1B first
        assert resolved[1].tokens == 2_000_260_358  # ~2B second


@pytest.mark.unit
def test_resolve_checkpoints_closest_mode(mock_logbook_dir_many_checkpoints: Path, mock_benchmark_file: Path):
    # 1. arrange - request checkpoints near 500M, 1B, 1.5B (but not exact)
    config = EvalConfig(
        logbook_dir=mock_logbook_dir_many_checkpoints,
        model_name_prefix="dms-test",
        eval_name_prefix="bench-v1",
        checkpoints=CheckpointSelectionConfig(mode="closest", tokens=[500_000_000, 1_000_000_000, 1_500_000_000]),
        benchmark_path=mock_benchmark_file,
        beam_search=BeamSearchConfig(beam_size=5, max_new_tokens=50),
    )

    # 2. act
    resolved = config.resolve_checkpoints()

    # 3. assert - should snap to nearest checkpoints
    assert len(resolved) == 3
    # ~500M -> 500_249_748
    assert resolved[0].tokens == 500_249_748
    # ~1B -> 1_000_148_934
    assert resolved[1].tokens == 1_000_148_934
    # ~1.5B -> 1_500_035_929
    assert resolved[2].tokens == 1_500_035_929


@pytest.mark.unit
def test_resolve_checkpoints_closest_mode_vs_specific_mode(
    mock_logbook_dir_many_checkpoints: Path, mock_benchmark_file: Path
):
    """demonstrates the key difference between 'closest' and 'specific' modes.

    - specific: requires exact token match, ignores non-existent targets
    - closest: finds nearest neighbor for each target, always returns something
    """
    # 1. arrange - request a token count that doesn't exist exactly
    non_existent_target = [500_000_000]  # actual checkpoint is at 500_249_748

    specific_config = EvalConfig(
        logbook_dir=mock_logbook_dir_many_checkpoints,
        model_name_prefix="dms-test",
        eval_name_prefix="bench-v1",
        checkpoints=CheckpointSelectionConfig(mode="specific", tokens=non_existent_target),
        benchmark_path=mock_benchmark_file,
        beam_search=BeamSearchConfig(beam_size=5, max_new_tokens=50),
    )

    closest_config = EvalConfig(
        logbook_dir=mock_logbook_dir_many_checkpoints,
        model_name_prefix="dms-test",
        eval_name_prefix="bench-v1",
        checkpoints=CheckpointSelectionConfig(mode="closest", tokens=non_existent_target),
        benchmark_path=mock_benchmark_file,
        beam_search=BeamSearchConfig(beam_size=5, max_new_tokens=50),
    )

    # 2. act
    specific_resolved = specific_config.resolve_checkpoints()
    closest_resolved = closest_config.resolve_checkpoints()

    # 3. assert
    # specific mode: no exact match -> empty result
    assert len(specific_resolved) == 0

    # closest mode: snaps to nearest -> finds 500_249_748
    assert len(closest_resolved) == 1
    assert closest_resolved[0].tokens == 500_249_748


@pytest.mark.unit
@pytest.mark.parametrize("reverse_checkpoints", [True, False])
def test_resolve_checkpoints_closest_mode_with_reverse(
    mock_logbook_dir_many_checkpoints: Path,
    mock_benchmark_file: Path,
    mock_stock_file: Path,
    reverse_checkpoints: bool,
):
    # 1. arrange
    config = EvalConfig(
        logbook_dir=mock_logbook_dir_many_checkpoints,
        model_name_prefix="dms-test",
        eval_name_prefix="bench-v1",
        checkpoints=CheckpointSelectionConfig(
            mode="closest", tokens=[500_000_000, 1_500_000_000], reverse=reverse_checkpoints
        ),
        benchmark_path=mock_benchmark_file,
        beam_search=BeamSearchConfig(beam_size=5, max_new_tokens=50),
    )

    # 2. act
    resolved = config.resolve_checkpoints()

    # 3. assert
    assert len(resolved) == 2
    if reverse_checkpoints:
        assert resolved[0].tokens == 1_500_035_929  # ~1.5B first when reversed
        assert resolved[1].tokens == 500_249_748  # ~500M second
    else:
        assert resolved[0].tokens == 500_249_748  # ~500M first
        assert resolved[1].tokens == 1_500_035_929  # ~1.5B second


# --- resolve_checkpoints with bounds tests ---


@pytest.mark.unit
def test_resolve_checkpoints_with_min_tokens_bound(mock_logbook_dir_full_run: Path, mock_benchmark_file: Path):
    """min_tokens filters out early checkpoints before mode logic runs."""
    # 1. arrange - only consider checkpoints >= 10B tokens
    config = EvalConfig(
        logbook_dir=mock_logbook_dir_full_run,
        model_name_prefix="dms-test",
        eval_name_prefix="bench-v1",
        checkpoints=CheckpointSelectionConfig(mode="latest", min_tokens=10e9),
        benchmark_path=mock_benchmark_file,
        beam_search=BeamSearchConfig(beam_size=5, max_new_tokens=50),
    )

    # 2. act
    resolved = config.resolve_checkpoints()

    # 3. assert - "latest" should return the last checkpoint >= 10B
    assert len(resolved) == 1
    assert resolved[0].tokens == 19_900_187_746  # last checkpoint in fixture


@pytest.mark.unit
def test_resolve_checkpoints_with_max_tokens_bound(mock_logbook_dir_full_run: Path, mock_benchmark_file: Path):
    """max_tokens filters out late checkpoints before mode logic runs."""
    # 1. arrange - only consider checkpoints <= 1.05B tokens
    # note: actual checkpoint is at 1_000_148_934, slightly above 1e9
    config = EvalConfig(
        logbook_dir=mock_logbook_dir_full_run,
        model_name_prefix="dms-test",
        eval_name_prefix="bench-v1",
        checkpoints=CheckpointSelectionConfig(mode="latest", max_tokens=1_050_000_000),
        benchmark_path=mock_benchmark_file,
        beam_search=BeamSearchConfig(beam_size=5, max_new_tokens=50),
    )

    # 2. act
    resolved = config.resolve_checkpoints()

    # 3. assert - "latest" should return the last checkpoint <= 1.05B
    assert len(resolved) == 1
    assert resolved[0].tokens == 1_000_148_934  # ~1B, the last one under the bound


@pytest.mark.unit
def test_resolve_checkpoints_with_both_bounds(mock_logbook_dir_full_run: Path, mock_benchmark_file: Path):
    """both min and max bounds applied together."""
    # 1. arrange - only consider checkpoints in [5B, 10.1B] range
    # note: checkpoint at ~10B is 10_000_407_488, slightly above 10e9
    config = EvalConfig(
        logbook_dir=mock_logbook_dir_full_run,
        model_name_prefix="dms-test",
        eval_name_prefix="bench-v1",
        checkpoints=CheckpointSelectionConfig(mode="latest", min_tokens=5e9, max_tokens=10_100_000_000),
        benchmark_path=mock_benchmark_file,
        beam_search=BeamSearchConfig(beam_size=5, max_new_tokens=50),
    )

    # 2. act
    resolved = config.resolve_checkpoints()

    # 3. assert - "latest" within [5B, 10.1B]
    assert len(resolved) == 1
    assert resolved[0].tokens == 10_000_407_488  # ~10B


@pytest.mark.unit
def test_resolve_checkpoints_bounds_affect_latest_mode(mock_logbook_dir_full_run: Path, mock_benchmark_file: Path):
    """latest mode returns latest *within bounds*, not global latest."""
    # 1. arrange - cap at 5.1B, so "latest" is constrained
    # note: checkpoint at ~5B is 5_000_066_406, slightly above 5e9
    config = EvalConfig(
        logbook_dir=mock_logbook_dir_full_run,
        model_name_prefix="dms-test",
        eval_name_prefix="bench-v1",
        checkpoints=CheckpointSelectionConfig(mode="latest", max_tokens=5_100_000_000),
        benchmark_path=mock_benchmark_file,
        beam_search=BeamSearchConfig(beam_size=5, max_new_tokens=50),
    )

    # 2. act
    resolved = config.resolve_checkpoints()

    # 3. assert
    assert len(resolved) == 1
    assert resolved[0].tokens == 5_000_066_406  # ~5B, not ~20B


@pytest.mark.unit
def test_resolve_checkpoints_bounds_affect_sweep_mode(mock_logbook_dir_full_run: Path, mock_benchmark_file: Path):
    """sweep mode operates on bounded subset only."""
    # 1. arrange - sweep every 10th checkpoint, but only in [5B, 10.1B] range
    # note: actual checkpoints are slightly above round numbers
    config = EvalConfig(
        logbook_dir=mock_logbook_dir_full_run,
        model_name_prefix="dms-test",
        eval_name_prefix="bench-v1",
        checkpoints=CheckpointSelectionConfig(mode="sweep", every_n=10, min_tokens=5e9, max_tokens=10_100_000_000),
        benchmark_path=mock_benchmark_file,
        beam_search=BeamSearchConfig(beam_size=5, max_new_tokens=50),
    )

    # 2. act
    resolved = config.resolve_checkpoints()

    # 3. assert - there are 51 checkpoints in [5B, 10.1B], sweep every 10 = 6 checkpoints
    # checkpoints in range: tokens_5000066406 to tokens_10000407488
    assert len(resolved) == 6
    # all should be within bounds
    for ckpt in resolved:
        assert 5_000_000_000 <= ckpt.tokens <= 10_100_000_000


@pytest.mark.unit
def test_resolve_checkpoints_bounds_affect_interval_mode(mock_logbook_dir_full_run: Path, mock_benchmark_file: Path):
    """interval mode operates on bounded subset only."""
    # 1. arrange - 1B interval, but only in [5B, 10B] range
    config = EvalConfig(
        logbook_dir=mock_logbook_dir_full_run,
        model_name_prefix="dms-test",
        eval_name_prefix="bench-v1",
        checkpoints=CheckpointSelectionConfig(mode="interval", token_interval=1e9, min_tokens=5e9, max_tokens=10e9),
        benchmark_path=mock_benchmark_file,
        beam_search=BeamSearchConfig(beam_size=5, max_new_tokens=50),
    )

    # 2. act
    resolved = config.resolve_checkpoints()

    # 3. assert - grid points within [5B, 10B]: 5B, 6B, 7B, 8B, 9B, 10B = 6 points
    # but _select_interval starts at interval (1B) not 0, so grid is 1B, 2B, 3B...
    # after bounds filtering, available range is [5B, 10B]
    # grid points relative to filtered set: still snaps to 5B, 6B, 7B, 8B, 9B, 10B
    assert len(resolved) == 6
    # verify they're roughly at 5B, 6B, 7B, 8B, 9B, 10B
    expected_approx = [5e9, 6e9, 7e9, 8e9, 9e9, 10e9]
    for ckpt, expected in zip(resolved, expected_approx, strict=False):
        assert abs(ckpt.tokens - expected) < 500_000_000  # within 0.5B tolerance


@pytest.mark.unit
def test_resolve_checkpoints_bounds_affect_closest_mode(mock_logbook_dir_full_run: Path, mock_benchmark_file: Path):
    """closest mode snaps to checkpoints within bounds only."""
    # 1. arrange - request 1B, 5B, 15B but cap at 10.1B max
    # note: actual checkpoints are slightly above round numbers
    config = EvalConfig(
        logbook_dir=mock_logbook_dir_full_run,
        model_name_prefix="dms-test",
        eval_name_prefix="bench-v1",
        checkpoints=CheckpointSelectionConfig(
            mode="closest", tokens=[int(1e9), int(5e9), int(15e9)], max_tokens=10_100_000_000
        ),
        benchmark_path=mock_benchmark_file,
        beam_search=BeamSearchConfig(beam_size=5, max_new_tokens=50),
    )

    # 2. act
    resolved = config.resolve_checkpoints()

    # 3. assert - 15B target snaps to 10B (max available after bounds)
    assert len(resolved) == 3
    assert resolved[0].tokens == 1_000_148_934  # ~1B
    assert resolved[1].tokens == 5_000_066_406  # ~5B
    assert resolved[2].tokens == 10_000_407_488  # 15B -> snaps to ~10B (max)


@pytest.mark.unit
def test_resolve_checkpoints_fails_when_bounds_exclude_all(mock_logbook_dir_full_run: Path, mock_benchmark_file: Path):
    """raises ConfigurationError when bounds are too restrictive."""
    # 1. arrange - bounds that exclude everything (run only goes to ~20B)
    config = EvalConfig(
        logbook_dir=mock_logbook_dir_full_run,
        model_name_prefix="dms-test",
        eval_name_prefix="bench-v1",
        checkpoints=CheckpointSelectionConfig(mode="latest", min_tokens=50e9, max_tokens=100e9),
        benchmark_path=mock_benchmark_file,
        beam_search=BeamSearchConfig(beam_size=5, max_new_tokens=50),
    )

    # 2. act & 3. assert
    with pytest.raises(ConfigurationError, match="no checkpoints found within bounds") as exc_info:
        config.resolve_checkpoints()
    assert exc_info.value.code == "config.checkpoint_bounds_exclude_all"


@pytest.mark.unit
def test_resolve_checkpoints_bounds_with_realistic_workflow(mock_logbook_dir_full_run: Path, mock_benchmark_file: Path):
    """realistic workflow: evaluate every 2B tokens in the [5B, 15.1B] range."""
    # 1. arrange
    # note: actual checkpoints are slightly above round numbers
    config = EvalConfig(
        logbook_dir=mock_logbook_dir_full_run,
        model_name_prefix="dms-test",
        eval_name_prefix="bench-v1",
        checkpoints=CheckpointSelectionConfig(
            mode="interval", token_interval=2e9, min_tokens=5e9, max_tokens=15_100_000_000
        ),
        benchmark_path=mock_benchmark_file,
        beam_search=BeamSearchConfig(beam_size=5, max_new_tokens=50),
    )

    # 2. act
    resolved = config.resolve_checkpoints()

    # 3. assert - grid at 2B intervals within [5B, 15.1B]
    # grid points: 2B, 4B, 6B, 8B, 10B, 12B, 14B... with max ~15B
    # snapping to filtered [5B, 15.1B] range gives: ~5B (2B grid), ~6B, ~8B, ~10B, ~12B, ~14B
    # plus the latest checkpoint inside the requested bounds.
    assert len(resolved) == 7
    assert resolved[-1].tokens == 15_000_309_446
    # verify they're roughly at expected grid points
    for ckpt in resolved:
        assert 5_000_000_000 <= ckpt.tokens <= 15_100_000_000
