import json
import os
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional

SCRIPT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
sys.path.append(os.path.dirname(SCRIPT_DIR))

import networkx as nx
import numpy as np
from orquestra.integrations.qulacs.simulator import QulacsSimulator
from orquestra.opt.problems.maxcut import MaxCut
from orquestra.quantum.operators import PauliSum, PauliTerm

from qaoa.data_generation import (
    generate_data,
    prepare_cost_function,
    save_hamiltonians,
    perform_2D_scan,
)
from qaoa.hamiltonian_generation import assign_random_weights, assign_weight_for_term
from qaoa.utils import calculate_plot_extents, generate_timestamp_str


from ripser import ripser
from persim import plot_diagrams
from matplotlib import pyplot as plt
from scipy.stats import qmc

from utils.file_utils import save_landscape, save_persistence_diagrams
from qaoa.data_generation import generate_landscape

try:
    import psutil
except ImportError:
    psutil = None  # type: ignore

BASE_DIR = Path(__file__).resolve().parent.parent
LANDSCAPE_DIR = BASE_DIR / "resources" / "QAOA_H2_test" / "landscapes"
RESULTS_BASE_DIR = BASE_DIR / "experiment_results" / "Initial_QAOA_tests" / "H2"
# Limit the number of sample points per landscape so the test run finishes in time.
# Use None or a non-positive number to disable downsampling.
MAX_POINTS_PER_LANDSCAPE = 1000

backend = QulacsSimulator()
scan_resolution = 101  # 31^2 approx 1000, was 101, but too much for persistene
num_runs = 1


def _downsample_landscape(landscape: np.ndarray) -> np.ndarray:
    if MAX_POINTS_PER_LANDSCAPE is None or MAX_POINTS_PER_LANDSCAPE <= 0:
        return landscape
    if len(landscape) <= MAX_POINTS_PER_LANDSCAPE:
        return landscape
    rng = np.random.default_rng(0)
    indices = np.sort(
        rng.choice(len(landscape), size=MAX_POINTS_PER_LANDSCAPE, replace=False)
    )
    return landscape[indices]


def _current_ram_mb() -> Optional[float]:
    if psutil is None:
        return None
    proc = psutil.Process()
    return proc.memory_info().rss / (1024 * 1024)


def _fmt_mb(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def generate_loss_landscapes_for_test():
    """
    Generates 9 QAOA loss landscapes. Number of qubits is always 3.
    p = 1,2,3 (number of repititions of cost and mixer operator in QAOA circuit)
    Samples points are 5k, 10k, 15k generated using Latin Hypercube sampling in
    the hypercube [-0.5pi, 0.5pi]^2p (i.e. Dimension is 2, 4, 6).
    """
    # generate and save hamiltonian
    num_qubits = 3
    hamiltonians_dict = {}
    G_complete_graph = nx.complete_graph(num_qubits)
    weighted_MaxCut_hamil = MaxCut().get_hamiltonian(G_complete_graph)
    weighted_MaxCut_hamil = assign_weight_for_term(
        weighted_MaxCut_hamil, PauliTerm("I0"), 0
    )
    file_label = f"ham_MAXCUT_weighted_-10_to_10_qubits_{num_qubits}_run_0"
    hamiltonian = assign_random_weights(weighted_MaxCut_hamil)
    hamiltonians_dict[file_label] = hamiltonian
    timestamp = generate_timestamp_str()
    save_hamiltonians(hamiltonians_dict, timestamp_str=timestamp)

    for N in [5000, 10000, 15000]:
        for p in range(1, 4):
            n = 2 * p

            # load correct sample points
            s = f"samples_LHS_{N}_-0.5pi_0.5pi.json"
            samples_file_name = BASE_DIR / "resources" / f"sample_points_{n}D" / s
            with samples_file_name.open() as f:
                sample_points = np.asarray(json.load(f))

            # compute and save loss landscape
            cost_function = prepare_cost_function(hamiltonian, backend)
            landscape = generate_landscape(cost_function, sample_points)
            save_landscape(
                landscape,
                ham_file_label=file_label,
                sample_points_file_label=s,
                timestamp=timestamp,
                p=p,
            )


def main():
    """
    Perform TDA on QAOA loss landscape for N=5k, 10k, 15k (number of sample points) and
    dim = 2, 4, 6 (dimension of sample points), i.e. 3D, 5D and 7D data points that are analyzed.
    Computes homologies up to dimension 2 (H_0, H_1, H_2).
    """
    # load loss landscape
    timestamp = generate_timestamp_str()
    result_dir = RESULTS_BASE_DIR / f"persistence_{timestamp}"
    result_dir.mkdir(parents=True, exist_ok=True)
    # create txt file (overview over runtimes)
    runtime_file = result_dir / f"persistence_runtimes_{timestamp}.txt"
    runtime_file.write_text(
        "Persistence runtimes (H2, ripser package) for 3qubit QAOA \n"
        "Columns: start_ts | end_ts | N | p | points_used | time | ram_before_mb | ram_after_mb | notes\n"
        "Sampling method: Latin Hypercube Sampling"
    )
    # compute persistence diagrams
    for N in [5000, 10000, 15000]:
        for p in range(1, 4):
            loop_start_ts = datetime.now()
            start_ts_str = loop_start_ts.isoformat()
            mem_before = _current_ram_mb()
            # load landscape
            ham_file_label = "ham_MAXCUT_weighted_-10_to_10_qubits_3"
            sample_file_label = f"LHS_{N}"
            landscape_file_name = (
                f"landscape_{ham_file_label}_{sample_file_label}_p_{p}.json"
            )
            landscape_path = LANDSCAPE_DIR / landscape_file_name
            with landscape_path.open() as f:
                landscape_dict = json.load(f)
            landscape = np.asarray(landscape_dict["landscape"])
            original_points = len(landscape)
            landscape = _downsample_landscape(landscape)
            points_used = len(landscape)
            if points_used != original_points:
                print(
                    f"Downsampled from {original_points} to {points_used} points for N={N}, p={p}"
                )

            # analyze landscape (TDA)
            ripser_result = ripser(landscape, maxdim=2)  # todo: change maxdim to 2
            mem_after = _current_ram_mb()
            # save tda result
            save_persistence_diagrams(
                ripser_result,
                N,
                ham_file_label,
                sample_file_label,
                timestamp=timestamp,
                p=p,
                id="",
                points_used=points_used,
            )

            # create persistence diagram (plot) and save it
            diagrams = ripser_result["dgms"]
            plot_diagrams(
                diagrams, show=False
            )  # axis limits fit transformed loss values (to [50,100])
            plots_dir = result_dir / "plots"
            plots_dir.mkdir(exist_ok=True)
            file_name = f"persistence_N_{N}_p_{p}.png"
            plt.savefig(plots_dir / file_name)
            plt.close()

            # save runtime to txt file
            end_ts = datetime.now()
            elapse_time = end_ts - loop_start_ts
            output_line = (
                f"{start_ts_str} | {end_ts.isoformat()} | N={N} | p={p} | "
                f"points_used={points_used} | time(H2): {elapse_time} | "
                f"ram_before_mb={_fmt_mb(mem_before)} | "
                f"ram_after_mb={_fmt_mb(mem_after)}"
            )
            print(output_line)
            with runtime_file.open("a") as text_file:
                text_file.write("\n" + output_line)


if __name__ == "__main__":
    main()

    # generate_loss_landscapes_for_test()
