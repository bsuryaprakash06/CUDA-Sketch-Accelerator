"""Unit tests for Python benchmark utilities, sample generator, and C++/CUDA header consistency."""

from pathlib import Path
import re
import cv2

from scripts.generate_sample_image import generate_sample_image
from scripts.plot_performance import load_comparison_metrics, plot_performance

REPO_ROOT = Path(__file__).resolve().parent.parent

SAMPLE_CSV = """Operation,Image_Width,Image_Height,CPU_Time_ms,GPU_Time_ms,Speedup
H2D_Transfer,1920,1080,0.000,1.250,0.000
Grayscale,1920,1080,4.500,0.180,25.000
Gaussian_Blur,1920,1080,18.200,0.450,40.444
Sobel_Edge,1920,1080,22.100,0.520,42.500
Pencil_Sketch,1920,1080,35.400,1.150,30.783
"""


def test_load_comparison_metrics_filters_zero_cpu_rows(tmp_path: Path) -> None:
    csv_path = tmp_path / "metrics.csv"
    csv_path.write_text(SAMPLE_CSV, encoding="utf-8")

    df = load_comparison_metrics(csv_path)
    assert "H2D_Transfer" not in df["Operation"].values
    assert len(df) == 4
    assert list(df["Operation"]) == ["Grayscale", "Gaussian_Blur", "Sobel_Edge", "Pencil_Sketch"]


def test_plot_performance_missing_csv_returns_false(tmp_path: Path) -> None:
    missing_csv = tmp_path / "does_not_exist.csv"
    assert plot_performance(missing_csv, output_dir=tmp_path) is False


def test_plot_performance_succeeds_on_valid_csv(tmp_path: Path) -> None:
    csv_path = tmp_path / "metrics.csv"
    csv_path.write_text(SAMPLE_CSV, encoding="utf-8")
    out_dir = tmp_path / "charts"

    result = plot_performance(csv_path, output_dir=out_dir)
    assert result is True
    assert out_dir.exists()


def test_generate_sample_image_creates_valid_bgr_image(tmp_path: Path) -> None:
    out_img = tmp_path / "images" / "sample.jpg"
    returned_path = generate_sample_image(out_img, width=160, height=120)

    assert returned_path == out_img
    assert out_img.exists()

    loaded = cv2.imread(str(out_img), cv2.IMREAD_COLOR)
    assert loaded is not None
    assert loaded.shape == (120, 160, 3)


def test_header_launch_declarations_match_cuda_implementations() -> None:
    header_text = (REPO_ROOT / "include" / "gpu_kernels.cuh").read_text(encoding="utf-8")
    kernels_text = (REPO_ROOT / "src" / "gpu_kernels.cu").read_text(encoding="utf-8")
    sketch_text = (REPO_ROOT / "src" / "pencil_sketch.cu").read_text(encoding="utf-8")
    combined_cuda = kernels_text + "\n" + sketch_text

    declared_launchers = re.findall(r"void\s+(launch\w+)\s*\(", header_text)
    assert len(declared_launchers) == 7
    for fn_name in declared_launchers:
        assert f"void {fn_name}(" in combined_cuda
