"""Checks for the synthetic dataset and the scan-versus-integral comparison.

The full matrix is not run here. `python benchmarks/run_benchmarks.py` writes it.
"""

from benchmarks.datasets import image_sha256, load_dataset, resize_image
from benchmarks.profiling import iqr, median
from benchmarks.run_benchmarks import choose_variant, compare_statistics, sample_rectangles
from engine import reconstruct
from configuration import ReconstructionConfig
from benchmarks.datasets import image_at


def test_dataset_is_stable_and_split():
    first = load_dataset()
    second = load_dataset()
    assert [record["image_id"] for record in first] == [
        "portrait", "landscape", "architecture", "illustration", "texture",
    ]
    assert [record["split"] for record in first] == [
        "development", "development", "development", "test", "test",
    ]
    assert [record["sha256"] for record in first] == [record["sha256"] for record in second]
    assert all(record["image"].width == 256 for record in first)
    smaller = resize_image(first[0]["image"], 64)
    assert (smaller.width, smaller.height) == (64, 64)
    assert image_sha256(first[0]["image"]) == first[0]["sha256"]


def test_median_and_iqr():
    assert median([1.0, 2.0, 100.0]) == 2.0
    assert iqr([1.0, 1.0, 1.0]) == 0.0
    assert iqr([1.0, 2.0, 3.0, 4.0]) > 0.0


def test_scan_matches_integral_on_a_small_image():
    record = next(item for item in load_dataset() if item["image_id"] == "architecture")
    image = image_at(record, 32)
    measured = compare_statistics(image, sample_rectangles(32, 32, 15, count=20))
    assert measured["max_abs_mean"] < 1e-6
    assert measured["max_abs_sse"] < 1e-4
    assert measured["scan_query_ms"] > 0.0
    assert measured["integral_query_ms"] > 0.0


def test_variant_choice_uses_paired_differences():
    rows = []
    scores = {
        ("flat", 0.0, 0.0): 0.50,
        ("flat", 1.0, 1.0): 0.40,
        ("middle", 0.0, 0.0): 0.70,
        ("middle", 1.0, 1.0): 0.71,
        ("busy", 0.0, 0.0): 0.90,
        ("busy", 1.0, 1.0): 0.80,
    }
    for (image_id, edge_lambda, entropy_alpha), ssim in scores.items():
        rows.append({
            "image_id": image_id,
            "edge_lambda": edge_lambda,
            "entropy_alpha": entropy_alpha,
            "ssim": ssim,
            "total_ms": 10.0 if edge_lambda == 0.0 else 50.0,
        })
    assert choose_variant(rows) == (0.0, 0.0)


def test_uniform_benchmark_matches_the_engine_metric():
    from benchmarks.run_benchmarks import timed_reconstruct
    record = next(item for item in load_dataset() if item["image_id"] == "illustration")
    image = image_at(record, 48)
    measured = timed_reconstruct(image, "uniform", 50, "rectangle", 0.0, 0.0)
    rebuilt = reconstruct(
        image_at(record, 48),
        ReconstructionConfig(50, "uniform", "rectangle", 1, 1),
    )
    assert measured["mse"] == rebuilt.metrics["mse"]
    assert measured["actual_shapes"] >= 1
    assert measured["ssim"] is not None
